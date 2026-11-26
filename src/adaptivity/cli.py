"""Public command interface; run `python reproduce.py --help`."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from .repository import Repository, read_json, write_json


def run_worker(workspace: Path, job: str, **options) -> None:
    command = [sys.executable, "-m", "adaptivity.execution", "--workspace", str(workspace), "--job", job]
    for key, value in options.items():
        if value is True:
            command.append("--" + key.replace("_", "-"))
        elif value is not False and value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    environment = os.environ.copy()
    source = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
    environment["MPLBACKEND"] = "Agg"
    start = time.perf_counter()
    with (workspace.parent / "run.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            cwd=workspace,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
    write_json(
        workspace.parent / "run.json",
        {
            "job": job,
            "exit_code": code,
            "elapsed_seconds": time.perf_counter() - start,
            "status": "PASS" if code == 0 else "FAILED",
        },
    )
    if code:
        raise RuntimeError(f"{job} failed (exit {code}); see {workspace.parent / 'run.log'}.")


def training_plan(repo: Repository, experiment: str) -> dict:
    counts = {"1": 336, "2": 174, "3": 141, "all": 645, "recovery": 9, "frontier-value": 33}
    missing = []
    if experiment in ("3", "all") and not repo.has("task_family_scaling/config.json"):
        missing.append("task_family_scaling/config.json (in companion archives)")
    return {
        "experiment": experiment,
        "training_jobs": counts[experiment],
        "missing_inputs": missing,
        "ready": not missing,
        "note": "All uses 645 jobs because six recovery checkpoints are shared with experiment 2. Experiment 1 also constructs six query controls without training them.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check, plot and reproduce the paper's numerical experiments."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root (defaults to this source checkout).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser(
        "status", help="Show exactly what the supplied archive can verify; no scientific dependencies needed."
    )
    status.add_argument(
        "--strict", action="store_true", help="Exit 2 when the full frontier package is incomplete."
    )
    audit = sub.add_parser("audit", help="Verify hashes, arrays, seed statistics and recorded crossings.")
    audit.add_argument("--scope", choices=("available", "full"), default="available")
    audit.add_argument("--output", type=Path, default=Path("outputs/audit"))
    figs = sub.add_parser(
        "figures", help="Render six PNG/PDF figures from supplied summaries and plot records."
    )
    figs.add_argument("--output", type=Path, default=Path("outputs/figures"))
    replay = sub.add_parser(
        "replay", help="Re-evaluate checkpoints; compare saved errors without retraining."
    )
    replay.add_argument("--suite", choices=("quick", "all"), default="quick")
    replay.add_argument("--scope", choices=("available", "full"), default="available")
    replay.add_argument(
        "--all-noise",
        action="store_true",
        help="Evaluate value-frontier checkpoints at all 63 noise levels (expensive).",
    )
    replay.add_argument(
        "--comparison",
        choices=("exact", "numerical"),
        default="exact",
        help="exact: bitwise; numerical: explicit tolerance for continuous metrics, exact for hit/count diagnostics.",
    )
    replay.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Numerical-mode absolute tolerance (default 1e-6); no relative tolerance.",
    )
    replay.add_argument("--output", type=Path, default=Path("outputs/replay"))
    smoke = sub.add_parser(
        "smoke", help="Exercise two guidance and two joint-training updates, plus evaluation."
    )
    smoke.add_argument("--output", type=Path, default=Path("outputs/smoke"))
    train = sub.add_parser("train", help="Train original schedules in a fresh workspace (expensive).")
    train.add_argument(
        "--experiment", choices=("1", "2", "3", "all", "recovery", "frontier-value"), default="all"
    )
    train.add_argument("--workers", type=int, default=1)
    train.add_argument(
        "--plan", action="store_true", help="List the work and missing inputs without starting training."
    )
    train.add_argument("--output", type=Path, default=Path("outputs/fresh-training"))
    imp = sub.add_parser(
        "import-archives", help="Add the two companion archives without changing existing files."
    )
    imp.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        repo = Repository(args.repo)
        if args.command == "status":
            result = repo.status()
            print(json.dumps(result, indent=2))
            return 2 if args.strict and not result["full_frontier_inputs_available"] else 0
        if args.command == "import-archives":
            print(json.dumps(repo.import_archives(args.archives), indent=2))
            return 0
        if sys.flags.optimize:
            raise ValueError(
                "Run without -O/PYTHONOPTIMIZE: the frozen scientific code uses assertions for its checks."
            )
        if args.command == "train":
            if args.workers < 1:
                raise ValueError("--workers must be a positive integer.")
            plan = training_plan(repo, args.experiment)
            print(json.dumps(plan, indent=2))
            if args.plan:
                return 0 if plan["ready"] else 2
            if not plan["ready"]:
                raise FileNotFoundError(
                    "Import the companion frontier archives before this training selection."
                )
            workspace = repo.workspace(args.output, fresh=True)
            write_json(
                workspace / "fresh_run.json",
                {"experiment": args.experiment, "source": "organized repository", "weights_copied": False},
            )
            run_worker(workspace, "train", experiment=args.experiment, workers=args.workers)
        elif args.command == "audit":
            from .audit import run_audit

            output = repo.protect_output(args.output)
            result = run_audit(repo, args.scope)
            if args.scope == "full":
                workspace = repo.workspace(output / "full")
                run_worker(workspace, "full-audit")
                result["full_original_audit"] = read_json(workspace / "verification/array_audit.json")
                result["status"] = "PASS_FULL_SELECTED_PACKAGE"
            write_json(output / "audit.json", result)
            print(json.dumps(result, indent=2))
        elif args.command == "figures":
            from .figures import generate

            repo.verify_bytes()
            result = generate(repo, repo.protect_output(args.output))
            print(
                f"Rebuilt {result['count']} figures as PNG and PDF in {args.output}. Plotting does not replay checkpoints."
            )
        elif args.command in ("smoke", "replay"):
            if args.command == "replay" and (not math.isfinite(args.atol) or args.atol < 0):
                raise ValueError("--atol must be finite and nonnegative.")
            if args.command == "replay" and args.scope == "full" and repo.missing_full_frontier_inputs():
                raise FileNotFoundError(
                    "Full replay requires both companion frontier archives; use --scope available for supplied inputs."
                )
            if args.command == "replay" and args.scope == "full" and args.comparison != "exact":
                raise ValueError("The original full-package replay supports --comparison exact only.")
            workspace = repo.workspace(args.output, fresh=args.command == "smoke")
            if args.command == "smoke":
                run_worker(workspace, "smoke")
            else:
                job = "full-replay" if args.scope == "full" else "replay"
                run_worker(
                    workspace,
                    job,
                    suite=args.suite,
                    all_noise=args.all_noise,
                    comparison=args.comparison,
                    atol=args.atol,
                )
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        if isinstance(error, ImportError):
            print(
                "Install the dependencies from requirements.txt; see README.md for the CPU setup.",
                file=sys.stderr,
            )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
