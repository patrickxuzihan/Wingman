import importlib.util
import json
from datetime import date

import pytest
import yaml

from wingman.protocol import REPO_ROOT, load_protocol
from wingman.runinfo import (
    META_FIELDS,
    build_meta,
    git_state,
    is_valid_run_id,
    make_run_id,
    package_versions,
    utc_now,
    write_run_record,
)


def test_make_run_id() -> None:
    assert make_run_id(date(2027, 1, 15), "imrc", "tinynet") == "20270115_imrc_tinynet"
    assert make_run_id(date(2027, 1, 15), "sim", "plan_only", seed=0) == "20270115_sim_plan_only_s0"
    with pytest.raises(ValueError, match="lowercase"):
        make_run_id(date(2027, 1, 15), "IMRC", "tinynet")
    with pytest.raises(ValueError, match="seed"):
        make_run_id(date(2027, 1, 15), "imrc", "tinynet", seed=-1)


@pytest.mark.parametrize(
    ("run_id", "valid"),
    [
        ("20270115_imrc_tinynet", True),
        ("20270115_aot_tinydet_s3", True),
        ("20270115_imrc", False),
        ("2027-01-15_imrc_tinynet", False),
        ("20270115_IMRC_tinynet", False),
    ],
)
def test_is_valid_run_id(run_id: str, valid: bool) -> None:
    assert is_valid_run_id(run_id) is valid


def test_meta_has_every_field_and_tolerates_missing_torch() -> None:
    meta = build_meta(
        "20270115_imrc_tinynet",
        protocol=load_protocol(),
        seed=None,
        started_at=utc_now(),
        finished_at=None,
        repo_dir=REPO_ROOT,
    )
    assert tuple(meta) == META_FIELDS
    packages = meta["packages"]
    assert set(packages) >= {"numpy", "torch", "onnxruntime", "opencv"}
    assert packages["numpy"] is not None
    if importlib.util.find_spec("torch") is None:
        assert packages["torch"] is None
    json.dumps(meta)  # JSON-serialisable


def test_build_meta_rejects_bad_run_ids() -> None:
    with pytest.raises(ValueError, match="does not look like"):
        build_meta(
            "run1",
            protocol=load_protocol(),
            seed=None,
            started_at=utc_now(),
            finished_at=None,
            repo_dir=REPO_ROOT,
        )


def test_missing_package_is_none() -> None:
    assert package_versions({"nothing": ("surely-not-an-installed-distribution",)}) == {
        "nothing": None
    }


def test_git_state_outside_a_repository(tmp_path) -> None:
    assert git_state(tmp_path) == (None, None)


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="not a git checkout")
def test_git_state_inside_the_repository() -> None:
    commit, dirty = git_state(REPO_ROOT)
    assert commit is not None
    assert len(commit) == 40
    assert isinstance(dirty, bool)


def test_write_run_record(tmp_path) -> None:
    run_dir = tmp_path / "results" / "20270115_imrc_tinynet"
    config = {"model": {"width": 16}, "note": "synthetic smoke run"}
    meta = {"run_id": "20270115_imrc_tinynet", "packages": {"torch": None}}
    write_run_record(run_dir, config=config, meta=meta)
    assert yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) == config
    assert json.loads((run_dir / "meta.json").read_text(encoding="utf-8")) == meta
