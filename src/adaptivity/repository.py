"""Resolve archived paths without changing frozen scientific sources.

The manifest maps the original flat experiment workspace to readable repository
folders. Execution uses copies: historical scripts can write summaries without
modifying reference measurements or checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_relative(name: str) -> Path:
    """Accept portable, relative archive paths only."""
    value = PurePosixPath(name)
    if (
        not name
        or not value.parts
        or value.is_absolute()
        or ".." in value.parts
        or "\\" in name
        or ":" in name
    ):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return Path(*value.parts)


def repository_location(original: str) -> Path:
    path = safe_relative(original)
    core = {"agentic.py", "compiled_queries.py", "noise_study.py", "query_budget.py", "query_scaling.py"}
    portable = {"reproduce.py", "adaptive_frontiers.py", "noiseless_budgets.py"}
    if len(path.parts) == 1 and path.suffix == ".py":
        group = (
            "core"
            if path.name in core
            else "portable"
            if path.name in portable
            else "reports"
            if "report" in path.stem or "finalize" in path.stem
            else "studies"
        )
        return Path("experiments") / group / path
    if path.parts[0] == "historical_sources":
        return Path("experiments/historical") / path.name
    if len(path.parts) == 2 and path.name == "config.json":
        return Path("configs") / (path.parts[0] + ".json")
    if path.parts[0] == "verification":
        return Path("provenance/supplied_verification") / Path(*path.parts[1:])
    if len(path.parts) == 1:
        return Path("provenance/original") / path
    return Path("artifacts/reference") / path


class Repository:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.manifest_path = self.root / "provenance/archive_manifest.json"
        if not self.manifest_path.is_file():
            raise ValueError(f"Not a repository root: {self.root}; use --repo PATH.")
        self.manifest = read_json(self.manifest_path)
        self.entries = {entry["original_path"]: entry for entry in self.manifest["files"]}
        if len(self.entries) != len(self.manifest["files"]):
            raise ValueError("Duplicate original paths in archive manifest.")
        destinations = [entry["path"] for entry in self.entries.values()]
        if len(destinations) != len(set(destinations)):
            raise ValueError("Duplicate repository destinations in archive manifest.")
        for name, entry in self.entries.items():
            safe_relative(name)
            safe_relative(entry["path"])

    def path(self, original: str) -> Path:
        entry = self.entries.get(original)
        if entry is None:
            raise FileNotFoundError(f"Not supplied: {original}")
        return self.root / entry["path"]

    def read(self, original: str) -> Any:
        return read_json(self.path(original))

    def has(self, original: str) -> bool:
        return original in self.entries and self.path(original).is_file()

    def verify_bytes(self) -> dict[str, int]:
        total = 0
        for name, entry in self.entries.items():
            path = self.path(name)
            if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                raise ValueError(f"Archive integrity mismatch: {name} -> {path}")
            total += entry["bytes"]
        return {"files_verified": len(self.entries), "bytes_verified": total}

    def missing_full_frontier_inputs(self) -> list[str]:
        required = [
            f"task_family_scaling/{name}.json"
            for name in ("config", "selection", "results", "summary", "frontiers")
        ]
        config = self.read("uniform_query_frontier_26/config.json")
        for n in config["budgets"]:
            for seed in config["seeds"]:
                for level in config["test_noise_levels"]:
                    key = f"{level:.4f}".rstrip("0").rstrip(".").replace(".", "p")
                    required.append(
                        f"uniform_query_frontier_26/per_task/primary_value_guided_n{n}_seed{seed}_test{key}.npz"
                    )
        if self.has("task_family_scaling/selection.json"):
            for entry in self.read("task_family_scaling/selection.json"):
                required += [entry["checkpoint"], entry["history"]]
                if "packed_errors" in entry:
                    required.append(entry["packed_errors"])
                elif entry["condition"] != "hard_value":
                    for level in config["test_noise_levels"]:
                        key = f"{level:.4f}".rstrip("0").rstrip(".").replace(".", "p")
                        required.append(f"{entry['error_directory']}/{entry['error_prefix']}_test{key}.npz")
        return sorted({name for name in required if not self.has(name)})

    def status(self) -> dict[str, Any]:
        missing = self.missing_full_frontier_inputs()
        counts = {}
        for name in self.entries:
            if "/models/" in name and name.endswith(".pt"):
                folder = name.split("/")[0]
                counts[folder] = counts.get(folder, 0) + 1
        return {
            "archive_files": len(self.entries),
            "checkpoint_files_by_study": counts,
            "recorded_npz_files": sum(n.endswith(".npz") and "/per_task/" in n for n in self.entries),
            "full_frontier_inputs_available": not missing,
            "missing_input_count": len(missing),
            "missing_input_examples": missing[:8],
            "companion_archives": [
                "reproducibility_frontiers_value.zip",
                "reproducibility_frontiers_address.zip",
            ],
            "coverage": "complete selected package"
            if not missing
            else "partial: frontier plot data and value checkpoints are present; full frontier raw data are incomplete",
        }

    def protect_output(self, output: Path) -> Path:
        path = output.resolve()
        if path == self.root or self.root.is_relative_to(path):
            raise ValueError("Output must not replace the repository or one of its parent directories.")
        for directory in ("artifacts", "configs", "docs", "experiments", "provenance", "src", "tests"):
            if path.is_relative_to(self.root / directory):
                raise ValueError(f"Use outputs/ or a directory outside the repository, not {directory}/.")
        return path

    def workspace(self, output: Path, *, fresh: bool = False) -> Path:
        output = self.protect_output(output)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
        self.verify_bytes()
        output.mkdir(parents=True)
        workspace = output / "workspace"
        workspace.mkdir()
        for name, entry in self.entries.items():
            if name.startswith("verification/"):
                continue
            if fresh and not (
                name.endswith(".py") or name.endswith("/config.json") or name == "source_manifest.json"
            ):
                continue
            dest = workspace / safe_relative(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / entry["path"], dest)
        return workspace

    def import_archives(self, archives: list[Path]) -> dict[str, int]:
        """Add companion archives, rejecting conflicts before modifying the tree."""
        self.verify_bytes()
        pending: dict[str, tuple[Path, str, dict[str, Any]]] = {}
        destinations = {entry["path"] for entry in self.entries.values()}
        archive_records = []
        for archive in archives:
            archive_records.append({"name": archive.name, "sha256": sha256(archive)})
            with ZipFile(archive) as packed:
                for item in packed.infolist():
                    if item.is_dir():
                        continue
                    path = safe_relative(item.filename)
                    if path.parts[0] != "reproducibility" or len(path.parts) < 2:
                        raise ValueError(f"Expected reproducibility/ archive root: {item.filename}")
                    name = Path(*path.parts[1:]).as_posix()
                    digest = hashlib.sha256(packed.read(item)).hexdigest()
                    old = self.entries.get(name) or (pending[name][2] if name in pending else None)
                    if old:
                        if old["sha256"] != digest:
                            raise ValueError(f"Archive conflicts with a preserved file: {name}")
                        continue
                    entry = {
                        "original_path": name,
                        "path": repository_location(name).as_posix(),
                        "sha256": digest,
                        "bytes": item.file_size,
                    }
                    target = self.root / entry["path"]
                    if entry["path"] in destinations:
                        raise ValueError(f"Two archive paths map to the same destination: {target}")
                    if target.exists():
                        raise ValueError(f"Untracked destination exists: {target}")
                    destinations.add(entry["path"])
                    pending[name] = (archive, item.filename, entry)
        # Each input was inspected before any write. Keep a rollback list for I/O failures.
        created = []
        try:
            for archive, filename, entry in pending.values():
                target = self.root / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                with ZipFile(archive) as packed, packed.open(filename) as source:
                    with target.open("xb") as dest:
                        created.append(target)
                        shutil.copyfileobj(source, dest)
                if sha256(target) != entry["sha256"]:
                    raise ValueError(f"Archive changed during import: {filename}")
            manifest = dict(self.manifest)
            manifest["files"] = sorted(
                [*self.entries.values(), *(v[2] for v in pending.values())], key=lambda e: e["original_path"]
            )
            manifest["archives"] = self.manifest["archives"] + [
                r for r in archive_records if r not in self.manifest["archives"]
            ]
            write_json(self.manifest_path, manifest)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        return {"new_files": len(pending), "total_files": len(manifest["files"])}
