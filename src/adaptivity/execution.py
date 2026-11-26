"""Run frozen scientific modules in a separate process and isolated workspace.

This module deliberately imports the original flat module names only after the
workspace has been selected. No random stream, model, optimizer or loss changes.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

from .metrics import selected_noise
from .repository import read_json, write_json


def replay(
    workspace: Path, suite: str, all_noise: bool, comparison: str = "exact", atol: float = 1e-6
) -> dict:
    import agentic as ag
    import query_budget as qb
    import training_noise as tn
    import uniform_query_frontier_26 as fr

    quick = suite == "quick"
    records = []
    arrays_compared = 0
    comparisons = []

    def check_values(actual, expected, label, *, discrete=False):
        a, b = ag.np.asarray(actual), ag.np.asarray(expected)
        if a.shape != b.shape or not ag.np.isfinite(a).all() or not ag.np.isfinite(b).all():
            raise ValueError(f"Replay shape/finiteness mismatch: {label}")
        residual = float(ag.np.max(ag.np.abs(a.astype(float) - b.astype(float))))
        exact = ag.np.array_equal(a, b)
        tolerance = 0.0 if comparison == "exact" or discrete else atol
        comparisons.append(
            {
                "label": label,
                "exact": bool(exact),
                "maximum_absolute_difference": residual,
                "absolute_tolerance": tolerance,
                "passed": residual <= tolerance,
            }
        )

    def compare(label, actual, path):
        nonlocal arrays_compared
        with ag.np.load(path, allow_pickle=False) as expected:
            for metric in expected.files:
                if metric not in actual:
                    raise ValueError(f"Missing replay metric: {label}:{metric}")
                discrete = "hit" in metric or "count" in metric or metric == "close_pair_fraction"
                check_values(actual[metric], expected[metric], f"{label}:{metric}", discrete=discrete)
                arrays_compared += 1
        records.append({"condition": label, "verification": comparison + " per-task comparison"})
        print("Checked", label, flush=True)

    latent = ag.torch.rand(512, 3, generator=ag.torch.Generator().manual_seed(20261006))
    for folder in ("results", "simple_address_control", "simple_value_control"):
        paths = sorted(p for p in (workspace / folder / "models").glob("*.pt") if "_compiled_" not in p.name)
        if quick:
            paths = [p for p in paths if "_guided_seed0" in p.name]
        for path in paths:
            saved = ag.torch.load(path, map_location="cpu", weights_only=False)
            model = ag.Learner(saved["method"], saved["family"], saved["config"]["depth"])
            model.load_state_dict(saved["state_dict"])
            _, _, arrays = ag.evaluate(model, saved["family"], latent, saved["config"])
            compare(
                str(path.relative_to(workspace)),
                arrays,
                workspace / folder / "per_task" / (path.stem + ".npz"),
            )

    noise_rows = [r for r in read_json(workspace / "training_noise_study/results.json") if selected_noise(r)]
    if quick:
        noise_rows = [
            next(
                r
                for r in noise_rows
                if r["budget"] == 4
                and r["seed"] == 0
                and r["method"] == "guided"
                and r["pretrain_noise"] == 0
                and r["joint_noise"] == 0.02
                and r["test_noise"] == 0.02
            )
        ]
    for row in noise_rows:
        spec = {
            k: row[k]
            for k in (
                "family",
                "method",
                "budget",
                "seed",
                "pretrain_noise",
                "joint_noise",
                "reused",
                "checkpoint",
            )
        }
        model, saved = tn.load_model(spec)
        tasks, noise = qb.data(row["tasks"], row["repeats"])
        _, arrays, _ = qb.evaluate(model, row["family"], saved["config"], row["test_noise"], tasks, noise)
        compare(
            row["per_task_file"], arrays, workspace / "training_noise_study/per_task" / row["per_task_file"]
        )

    repeated = sorted(
        (workspace / "query_budget_extended/models").glob("repeated_value_guided_n4_*_noise0p02_first.pt")
    )
    for path in repeated[:1] if quick else repeated:
        saved = ag.torch.load(path, map_location="cpu", weights_only=False)
        model = qb.RepeatLearner(qb.BudgetLearner("guided", 3), (2, 1, 1))
        model.load_state_dict(saved["state_dict"])
        tasks, noise = qb.data(512, 8)
        _, arrays, _ = qb.evaluate(model, "value", saved["config"], 0.02, tasks, noise)
        filename = f"trained_repeat_value_guided_n4_seed{saved['seed']}_noise0p02_first.npz"
        compare(filename, arrays, workspace / "query_budget_extended/per_task" / filename)

    sweep = read_json(workspace / "noiseless_task_sweeps/results.json")
    if quick:
        sweep = [r for r in sweep if r["method"] == "guided" and r["budget"] == 3 and r["seed"] == 0]
    cfg = read_json(workspace / "noiseless_task_sweeps/config.json")
    for row in sweep:
        saved = ag.torch.load(workspace / row["checkpoint_file"], map_location="cpu", weights_only=False)
        model = qb.BudgetLearner(row["method"], row["budget"])
        model.load_state_dict(saved["state_dict"])
        tasks, noise = qb.data(512, 8)
        _, arrays, _ = qb.evaluate(model, row["family"], cfg, 0, tasks, noise)
        compare(row["checkpoint_file"], arrays, workspace / row["array_file"])
        val, normal = qb.data(128, 4, True)
        metrics, _, _ = qb.evaluate(model, row["family"], cfg, 0, val, normal, ngrid=129)
        best = min(r["mean_grid_sup"] for r in read_json(workspace / row["history_file"]))
        check_values(metrics["mean_grid_sup"], best, f"validation:{row['checkpoint_file']}")

    fr.configure()
    frontier_rows = read_json(workspace / "uniform_query_frontier_26/results.json")
    index = {(r["budget"], r["seed"], r["test_noise"]): r for r in frontier_rows}
    paths = sorted((workspace / "uniform_query_frontier_26/models").glob("*.pt"))
    if quick:
        paths = [workspace / "uniform_query_frontier_26/models/primary_value_guided_n26_seed0.pt"]
    frontier = []
    for path in paths:
        saved = ag.torch.load(path, map_location="cpu", weights_only=False)
        model = fr.Learner(saved["budget"])
        model.load_state_dict(saved["state_dict"])
        tasks, noise = fr.qs.data(512, 8)
        val, val_noise = fr.qs.data(128, 4, True)
        metrics, _, _ = qb.evaluate(model, "value", saved["config"], 0.08, val, val_noise, ngrid=129)
        check_values(
            metrics["mean_grid_sup"], saved["best_validation_error"], f"frontier validation:{path.name}"
        )
        for eta in fr.qs.NOISE if all_noise else [0.08]:
            metrics, arrays, _ = qb.evaluate(model, "value", saved["config"], eta, tasks, noise)
            row = index[saved["budget"], saved["seed"], eta]
            for key, value in metrics.items():
                discrete = "hit" in key or "count" in key or "close_pair_fraction" in key
                check_values(value, row[key], f"frontier:{path.name}:{eta}:{key}", discrete=discrete)
            recorded = workspace / "uniform_query_frontier_26/per_task" / row["per_task_file"]
            if recorded.is_file():
                compare(row["per_task_file"], arrays, recorded)
            frontier.append(
                {
                    "checkpoint": path.name,
                    "noise": eta,
                    "validation_and_12_means_comparison": comparison,
                    "per_task_arrays_compared": recorded.is_file(),
                }
            )
            print("Checked frontier validation + means", path.name, eta, flush=True)

    # Recompute the address-query curves displayed in Figure 4 from six weights.
    curves = read_json(workspace / "generated/address_query_curves.json")
    cue = ag.torch.linspace(0, 1, 1025)
    latent = ag.torch.stack((cue, ag.torch.full_like(cue, 0.5), ag.torch.ones_like(cue)), dim=1)
    for family, folder in (("address", "results"), ("address_linear", "simple_address_control")):
        for method in ("fixed", "adaptive", "guided"):
            saved = ag.torch.load(
                workspace / folder / "models" / f"{family}_{method}_seed0.pt",
                map_location="cpu",
                weights_only=False,
            )
            model = ag.Learner(method, family, saved["config"]["depth"])
            model.load_state_dict(saved["state_dict"])
            model.eval()
            with ag.torch.no_grad():
                task = ag.Tasks(family, latent)
                context = model.collect(task.query, len(cue))
            check_values(context[:, 4].tolist(), curves[family][method], f"address plot:{family}:{method}")
    return {
        "status": "PASS_FOR_AVAILABLE_SCOPE" if all(r["passed"] for r in comparisons) else "FAILED",
        "suite": suite,
        "per_task_replay_conditions": len(records),
        "metric_arrays_compared": arrays_compared,
        "comparison": comparison,
        "maximum_absolute_difference": max(r["maximum_absolute_difference"] for r in comparisons),
        "comparisons": comparisons,
        "all_comparisons_bitwise_equal": all(r["exact"] for r in comparisons),
        "records": records,
        "frontier_checks": frontier,
        "address_query_curves_replayed": 6,
        "python": platform.python_version(),
        "torch": ag.torch.__version__,
        "numpy": ag.np.__version__,
        "limitation": "Frontier replay compares saved per-task arrays only where present; otherwise it checks validation and recorded metric means, not missing original arrays.",
    }


def train(workspace: Path, experiment: str, workers: int) -> None:
    import reproduce as original

    if experiment in ("1", "2", "3", "all"):
        original.train_local(experiment, workers)
    elif experiment == "frontier-value":
        import uniform_query_frontier_26 as fr

        config = read_json(fr.OUT / "config.json")
        original.folders(fr.OUT)
        jobs = [("frontier", (n, seed, "primary", config)) for n in fr.BUDGETS for seed in (0, 1, 2)]
        original.pool(jobs, workers)
        fr.configure()
        for _, job in jobs:
            fr.evaluate_one(job)
        fr.summarize(fr.BUDGETS)
    elif experiment == "recovery":
        import query_budget as qb

        config = read_json(qb.OUT / "config.json")
        original.folders(qb.OUT)
        jobs = [("budget", ("value", "guided", n, seed, 0.02, config)) for n in (3, 4) for seed in (0, 1, 2)]
        jobs += [("budget", ("value", "guided", 4, seed, 0.02, config, "first")) for seed in (0, 1, 2)]
        original.pool(jobs, workers)
        qb.summarize()
        qb.inspect_policies()
    else:
        raise ValueError(experiment)
    write_json(workspace.parent / "training_result.json", {"status": "COMPLETED", "experiment": experiment})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--job", choices=("replay", "smoke", "train", "full-audit", "full-replay"), required=True
    )
    parser.add_argument("--suite", choices=("quick", "all"), default="quick")
    parser.add_argument("--all-noise", action="store_true")
    parser.add_argument("--comparison", choices=("exact", "numerical"), default="exact")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    sys.path.insert(0, str(workspace))
    started = time.perf_counter()
    if args.job == "replay":
        result = replay(workspace, args.suite, args.all_noise, args.comparison, args.atol)
        result["elapsed_seconds"] = time.perf_counter() - started
        write_json(workspace.parent / "replay.json", result)
        if result["status"] == "FAILED":
            failures = [r for r in result["comparisons"] if not r["passed"]]
            print(
                f"FAILED: {len(failures)} comparisons exceeded tolerance; maximum difference={result['maximum_absolute_difference']}. See replay.json.",
                flush=True,
            )
            return 1
    elif args.job == "train":
        train(workspace, args.experiment, args.workers)
    else:
        import reproduce as original

        if args.job == "smoke":
            original.smoke()
            result = read_json(workspace / "verification/smoke/smoke_result.json")
            result.update(
                status="PASS",
                elapsed_seconds=time.perf_counter() - started,
                limitation="Two guidance and two joint updates; not a scientific retraining.",
            )
            write_json(workspace.parent / "smoke.json", result)
        elif args.job == "full-audit":
            original.array_audit()
        else:
            original.replay(args.suite == "quick", args.all_noise)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
