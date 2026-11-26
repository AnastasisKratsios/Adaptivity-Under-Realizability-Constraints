import shutil
import sys
from pathlib import Path

import pytest

from adaptivity.repository import Repository


@pytest.fixture(scope="session")
def repo():
    return Repository(Path(__file__).resolve().parents[1])


@pytest.fixture(scope="session")
def scientific(repo, tmp_path_factory):
    """Import byte-identical scientific sources from a disposable flat folder."""
    workspace = tmp_path_factory.mktemp("frozen-sources")
    for name in repo.entries:
        if name.endswith(".py"):
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo.path(name), target)
    sys.path.insert(0, str(workspace))
    import agentic
    import query_budget
    import query_scaling

    return agentic, query_budget, query_scaling
