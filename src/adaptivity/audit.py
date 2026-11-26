"""Read-only checks of supplied bytes, measurements, summaries, and frontiers."""

from __future__ import annotations

import platform
from collections import defaultdict
from typing import Any

import numpy as np

from .metrics import first_crossing, seed_statistics, selected_noise
from .repository import Repository, sha256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float, label: str, tolerance: float = 1e-12) -> None:
    require(
        np.isfinite(actual) and np.isfinite(expected) and abs(actual - expected) <= tolerance,
        f"{label}: {actual!r} differs from {expected!r} (absolute tolerance {tolerance}).",
    )


def one(rows: list[dict[str, Any]], **selection: Any) -> dict[str, Any]:
    matches = [row for row in rows if all(row.get(k) == v for k, v in selection.items())]
    require(len(matches) == 1, f"Expected one row for {selection}; found {len(matches)}.")
    return matches[0]


def source_hashes(repo: Repository) -> dict[str, int]:
    manifest = repo.read("source_manifest.json")
    checks = 0
    for field in ("copied_sources_sha256", "portable_wrappers_sha256"):
        for name, digest in manifest[field].items():
            require(sha256(repo.path(name)) == digest, f"Frozen source changed: {name}")
            checks += 1
    historical = "historical_sources/agentic_training_noise.py"
    require(sha256(repo.path(historical)) == manifest["historical_agentic_sha256"], historical)
    # Historical configurations deliberately refer to the historical agentic.py.
    for name in ("uniform_query_frontier_26/config.json", "noiseless_task_sweeps/config.json"):
        for source, digest in repo.read(name)["source_hashes"].items():
            require(sha256(repo.path(source)) == digest, f"{name}: source hash {source}")
            checks += 1
    return {"frozen_source_checks": checks + 1}


def measurements(repo: Repository) -> dict[str, Any]:
    files = arrays = equal_means = 0
    maximum = 0.0
    directories = (
        "results",
        "simple_address_control",
        "simple_value_control",
        "query_budget_extended",
        "training_noise_study",
        "noiseless_task_sweeps",
        "uniform_query_frontier_26",
    )
    index = {}
    for directory in directories:
        for row in repo.read(f"{directory}/results.json"):
            filename = row.get(
                "per_task_file", f"{row.get('family')}_{row.get('method')}_seed{row.get('seed')}.npz"
            )
            key = f"{directory}/per_task/{filename}"
            require(key not in index, f"Ambiguous metric rows for {key}")
            index[key] = row
    for name in sorted(repo.entries):
        if "/per_task/" not in name or not name.endswith(".npz"):
            continue
        if name.startswith("task_family_scaling/"):
            continue  # Packed companion arrays are checked by the original full audit.
        require(name in index, f"No result row for supplied measurement: {name}")
        row = index[name]
        with np.load(repo.path(name), allow_pickle=False) as saved:
            expected_shape = (row["repeats"], row["tasks"]) if "repeats" in row else (512,)
            for metric in saved.files:
                values = saved[metric]
                require(values.shape == expected_shape, f"{name}:{metric}: shape {values.shape}")
                require(
                    values.dtype == np.float32 and np.isfinite(values).all(),
                    f"{name}:{metric}: dtype/finiteness",
                )
                require(np.all(values >= 0), f"{name}:{metric}: negative nonnegative metric")
                field = f"mean_{metric}"
                require(field in row, f"Missing {field} in {name}")
                difference = abs(float(values.mean()) - row[field])
                close(float(values.mean()), row[field], f"{name}:{metric}", 1e-8)
                maximum = max(maximum, difference)
                equal_means += difference == 0
                arrays += 1
                if row.get("test_noise", row.get("noise_std")) == 0 and values.ndim == 2:
                    require(
                        np.array_equal(values, np.repeat(values[:1], values.shape[0], axis=0)),
                        f"Zero-noise repetitions differ: {name}:{metric}",
                    )
        files += 1
    return {
        "npz_files": files,
        "metric_arrays": arrays,
        "exact_recorded_means": equal_means,
        "maximum_mean_absolute_difference": maximum,
        "absolute_tolerance": 1e-8,
    }


def summarize_groups(
    rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    keys: tuple[str, ...],
    metrics: tuple[str, ...],
) -> int:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for values, members in groups.items():
        members.sort(key=lambda row: row["seed"])
        require([row["seed"] for row in members] == [0, 1, 2], f"Incomplete seed group {values}")
        summary = one(summaries, **dict(zip(keys, values)))
        for metric in metrics:
            mean, sd = seed_statistics([row[f"mean_{metric}"] for row in members])
            close(mean, summary[f"mean_{metric}"], f"{values}:{metric} mean")
            close(sd, summary[f"seed_sd_{metric}"], f"{values}:{metric} seed SD")
    return len(groups)


def selected_results(repo: Repository) -> dict[str, int]:
    first = sum(
        (
            repo.read(f"{folder}/results.json")
            for folder in ("results", "simple_address_control", "simple_value_control")
        ),
        [],
    )
    require(len(first) == 48, "Expected 48 three-query runs.")
    counts = {
        "table_1_groups": summarize_groups(
            first,
            repo.read("simple_value_control/summary.json"),
            ("family", "method"),
            ("grid_sup", "q3_moving_hit"),
        )
    }
    sweep = repo.read("noiseless_task_sweeps/results.json")
    require(len(sweep) == 288, "Expected 288 noiseless agents.")
    for row in sweep:
        for field in ("array_file", "checkpoint_file", "history_file"):
            require(repo.has(row[field]), f"Missing noiseless input: {row[field]}")
        require(sha256(repo.path(row["checkpoint_file"])) == row["checkpoint_sha256"], row["checkpoint_file"])
        history = repo.read(row["history_file"])
        require([r["step"] for r in history] == list(range(0, 5001, 1000)), row["history_file"])
    counts["figure_5_groups"] = summarize_groups(
        sweep,
        repo.read("noiseless_task_sweeps/summary.json"),
        ("family", "method", "budget"),
        ("grid_sup", "any_moving_hit"),
    )
    noise = [row for row in repo.read("training_noise_study/results.json") if selected_noise(row)]
    require(len(noise) == 198, "Expected 198 selected training-noise conditions.")
    for row in noise:
        require(repo.has(f"training_noise_study/per_task/{row['per_task_file']}"), row["per_task_file"])
        require(sha256(repo.path(row["checkpoint"])) == row["checkpoint_sha256"], row["checkpoint"])
    counts["figure_6_and_table_4_groups"] = summarize_groups(
        noise,
        repo.read("training_noise_study/summary.json"),
        ("family", "method", "budget", "pretrain_noise", "joint_noise", "test_noise"),
        ("grid_sup", "any_moving_hit"),
    )
    recovery = [
        r
        for r in repo.read("query_budget_extended/results.json")
        if r["family"] == "value"
        and r["method"] == "guided"
        and r["noise_std"] == 0.02
        and (r["regime"], r["budget"], r["allocation"])
        in (("trained", 3, "free"), ("trained", 4, "free"), ("trained_repeat", 4, "first"))
    ]
    require(len(recovery) == 9, "Expected nine recovery conditions.")
    for row in recovery:
        require(repo.has(f"query_budget_extended/per_task/{row['per_task_file']}"), row["per_task_file"])
    counts["table_2_groups"] = summarize_groups(
        recovery,
        repo.read("query_budget_extended/summary.json"),
        ("family", "method", "noise_std", "regime", "budget", "allocation"),
        ("grid_sup",),
    )
    return counts


def frontier_aggregates(repo: Repository) -> dict[str, Any]:
    config = repo.read("uniform_query_frontier_26/config.json")
    rows = repo.read("uniform_query_frontier_26/results.json")
    summaries = repo.read("uniform_query_frontier_26/summary.json")
    frontiers = repo.read("uniform_query_frontier_26/frontiers.json")
    require(
        len(rows) == 2079 and len(summaries) == 693 and len(frontiers) == 176,
        "Incomplete value frontier metadata.",
    )
    row_index = {(r["budget"], r["seed"], r["test_noise"]): r for r in rows}
    require(len(row_index) == len(rows), "Duplicate frontier condition.")
    levels = config["test_noise_levels"]
    compared = 0
    for budget in config["budgets"]:
        curves = []
        for seed in config["seeds"]:
            key = f"primary_value_guided_n{budget}_seed{seed}"
            record = repo.read(f"uniform_query_frontier_26/training/{key}.json")
            history = repo.read(f"uniform_query_frontier_26/histories/{key}.json")
            require(
                sha256(repo.path(f"uniform_query_frontier_26/models/{key}.pt"))
                == record["checkpoint_sha256"],
                key,
            )
            require([r["step"] for r in history] == list(range(0, 10001, 1000)), key)
            best = min(history, key=lambda r: r["mean_grid_sup"])
            require(
                best["step"] == record["best_step"]
                and best["mean_grid_sup"] == record["best_validation_error"],
                key,
            )
            curve = []
            for eta in levels:
                row = row_index[budget, seed, eta]
                require(row["checkpoint_sha256"] == record["checkpoint_sha256"], key)
                curve.append(row["mean_grid_sup"])
            curves.append(curve)
        matrix = np.asarray(curves)
        for i, eta in enumerate(levels):
            mean, sd = seed_statistics(matrix[:, i])
            summary = one(summaries, budget=budget, test_noise=eta)
            close(mean, summary["mean_grid_sup"], "frontier seed mean")
            close(sd, summary["seed_sd_grid_sup"], "frontier seed SD")
        for seed, curve in [("mean", matrix.mean(0)), *zip(config["seeds"], matrix)]:
            for eps in config["error_thresholds"]:
                stored = one(frontiers, budget=budget, seed=seed, error_threshold=eps)
                expected = first_crossing(levels, curve, eps)
                for field, value in expected.items():
                    if isinstance(value, float):
                        close(value, stored[field], f"frontier {budget},{seed},{eps}:{field}")
                    else:
                        require(value == stored[field], f"frontier status {budget},{seed},{eps}")
                compared += 1
    plotted = repo.read("generated/adaptive_frontier_plot_data.json")
    require(len(plotted) == 176, "Expected 176 mean frontier plot records.")
    for row in plotted:
        if row["status"] == "bracketed":
            eps, a, b = row["error_threshold"], row["lower_error"], row["upper_error"]
            require(a <= eps < b, "Invalid plotted crossing bracket.")
            value = row["lower"] + (eps - a) * (row["upper"] - row["lower"]) / (b - a)
            close(value, row["noise"], "plotted interpolation")
        if row["condition"] == "hard_value":
            stored = one(frontiers, budget=row["budget"], seed="mean", error_threshold=row["error_threshold"])
            require(stored["status"] == row["status"], "Value plot/frontier status mismatch.")
            if row["noise"] is not None:
                close(row["noise"], stored["noise"], "Value plot/frontier crossing")
    return {
        "value_checkpoints_and_histories": 33,
        "value_summary_rows": 693,
        "value_frontier_records_reconstructed_from_recorded_means": compared,
        "four_family_plot_records": len(plotted),
        "limitation": "Aggregate consistency is checked; unavailable per-task frontier errors are not verified. Local bracket checks for the other families do not establish the first crossing.",
    }


def run_audit(repo: Repository, scope: str = "available") -> dict[str, Any]:
    if scope == "full" and repo.missing_full_frontier_inputs():
        raise FileNotFoundError(
            "Full audit requires both companion frontier archives. Run status, then import-archives."
        )
    result = {
        "scope": scope,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "integrity": repo.verify_bytes(),
        "sources": source_hashes(repo),
        "measurements": measurements(repo),
        "selected_results": selected_results(repo),
        "frontier_aggregates": frontier_aggregates(repo),
        "package": repo.status(),
    }
    result["status"] = (
        "PASS_FOR_AVAILABLE_SCOPE" if scope == "available" else "BASE_CHECKS_PASS_FULL_EXECUTION_REQUIRED"
    )
    return result
