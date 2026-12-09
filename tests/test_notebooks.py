"""Notebooks are thin launchers: valid nbformat 4, committed without outputs."""

import json

import pytest

from wingman.protocol import REPO_ROOT

NOTEBOOKS = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))


def test_there_are_notebooks() -> None:
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_clean(path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("code", "markdown")
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_clones_the_repository_without_credentials(path) -> None:
    source = "".join("".join(c["source"]) for c in json.loads(path.read_text())["cells"])
    assert "git clone" in source
    for forbidden in ("token", "git push", "git config user.email", "userdata.get"):
        assert forbidden not in source.lower()
