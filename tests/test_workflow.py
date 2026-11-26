import hashlib
from zipfile import ZipFile

import pytest

from adaptivity.audit import run_audit
from adaptivity.cli import main, training_plan
from adaptivity.repository import Repository, repository_location, safe_relative, write_json


@pytest.fixture
def miniature(tmp_path):
    root = tmp_path / "repo"
    path = root / "experiments/core/agentic.py"
    path.parent.mkdir(parents=True)
    content = b"# preserved scientific bytes\r\n"
    path.write_bytes(content)
    entry = {
        "original_path": "agentic.py",
        "path": "experiments/core/agentic.py",
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    write_json(
        root / "provenance/archive_manifest.json", {"schema_version": 1, "archives": [], "files": [entry]}
    )
    return Repository(root)


def test_integrity_detects_corruption(miniature):
    assert miniature.verify_bytes()["files_verified"] == 1
    miniature.path("agentic.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity mismatch"):
        miniature.verify_bytes()


def test_workspace_is_isolated_and_refuses_overwrite(miniature, tmp_path):
    output = tmp_path / "run"
    workspace = miniature.workspace(output)
    (workspace / "agentic.py").write_text("modified copy")
    assert miniature.path("agentic.py").read_bytes() == b"# preserved scientific bytes\r\n"
    with pytest.raises(FileExistsError):
        miniature.workspace(output)
    with pytest.raises(ValueError):
        miniature.workspace(miniature.root / "artifacts/bad")


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "reproducibility/../../escape", "D:/file", "a\\b"]
)
def test_unsafe_paths_rejected(name):
    with pytest.raises(ValueError):
        safe_relative(name)


def test_companion_import_and_conflict_atomicity(miniature, tmp_path):
    archive = tmp_path / "companion.zip"
    with ZipFile(archive, "w") as packed:
        packed.writestr("reproducibility/task_family_scaling/summary.json", "[]\n")
    result = miniature.import_archives([archive])
    assert result["new_files"] == 1
    updated = Repository(miniature.root)
    assert updated.read("task_family_scaling/summary.json") == []
    assert updated.verify_bytes()["files_verified"] == 2
    assert updated.import_archives([archive])["new_files"] == 0
    before = updated.manifest_path.read_bytes()
    with ZipFile(archive, "w") as packed:
        packed.writestr("reproducibility/task_family_scaling/new.json", "[]")
        packed.writestr("reproducibility/agentic.py", "unexpected changed source")
    with pytest.raises(ValueError, match="conflicts"):
        updated.import_archives([archive])
    assert before == updated.manifest_path.read_bytes()
    assert not (miniature.root / repository_location("task_family_scaling/new.json")).exists()


def test_zip_traversal_has_no_writes(miniature, tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as packed:
        packed.writestr("reproducibility/../../escape", "bad")
    with pytest.raises(ValueError):
        miniature.import_archives([archive])
    assert not (tmp_path / "escape").exists()
    assert miniature.verify_bytes()["files_verified"] == 1


def test_archive_layout_is_consistent(repo):
    for name, entry in repo.entries.items():
        assert repository_location(name).as_posix() == entry["path"]
    assert repo.verify_bytes()["files_verified"] >= 4822


def test_available_audit_and_full_scope_guard(repo):
    result = run_audit(repo)
    assert result["measurements"]["metric_arrays"] >= 6348
    assert result["selected_results"] == {
        "table_1_groups": 16,
        "figure_5_groups": 96,
        "figure_6_and_table_4_groups": 66,
        "table_2_groups": 3,
    }
    if not repo.status()["full_frontier_inputs_available"]:
        with pytest.raises(FileNotFoundError, match="companion"):
            run_audit(repo, "full")


def test_training_plans_are_read_only(repo, tmp_path):
    assert training_plan(repo, "1")["training_jobs"] == 336
    assert training_plan(repo, "2")["training_jobs"] == 174
    assert training_plan(repo, "recovery")["training_jobs"] == 9
    assert training_plan(repo, "all")["training_jobs"] == 645
    output = tmp_path / "not-created"
    assert (
        main(["--repo", str(repo.root), "train", "--experiment", "1", "--plan", "--output", str(output)]) == 0
    )
    assert not output.exists()


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_invalid_replay_tolerance_is_rejected(repo, tmp_path, value):
    output = tmp_path / "not-created"
    assert main(["--repo", str(repo.root), "replay", "--atol", value, "--output", str(output)]) == 2
    assert not output.exists()


def test_documentation_links_exist(repo):
    import re

    for name in ("README.md", "docs/reproducing.md", "docs/mathematics.md", "docs/validation.md"):
        path = repo.root / name
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" not in link and not link.startswith("#"):
                assert (path.parent / link.split("#")[0]).exists(), (name, link)


def test_citation_and_author_urls(repo):
    readme = (repo.root / "README.md").read_text()
    for url in (
        "https://arxiv.org/abs/2605.04995",
        "https://anastasiskratsios.github.io/",
        "http://www.pc-petersen.eu/",
        "https://sites.google.com/view/a-martina-neuman/home?authuser=0",
    ):
        assert url in readme
    assert "@article{kratsios2026adaptivity," in readme
    assert "@article{kratsios2026adaptivity," in (repo.root / "citation.bib").read_text()
