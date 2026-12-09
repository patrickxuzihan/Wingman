"""Run records under ``results/<run_id>/`` (GUIDE.md, section 5.8).

Package versions are read from installed distribution metadata, never by importing the
package, so recording the torch version does not import torch.
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from wingman.protocol import Protocol

RUN_ID_PATTERN = re.compile(r"^\d{8}_[a-z0-9]+_[a-z0-9]+(_[a-z0-9]+)*$")

# Package name in meta.json -> distributions that provide it, in order of preference.
TRACKED_PACKAGES: dict[str, tuple[str, ...]] = {
    "numpy": ("numpy",),
    "pyyaml": ("PyYAML",),
    "matplotlib": ("matplotlib",),
    "torch": ("torch",),
    "onnx": ("onnx",),
    "onnxruntime": ("onnxruntime", "onnxruntime-gpu"),
    "opencv": (
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
    ),
}

META_FIELDS = (
    "run_id",
    "seed",
    "git_commit",
    "git_dirty",
    "protocol_version",
    "protocol_digest",
    "python_version",
    "packages",
    "os",
    "cpu",
    "gpu",
    "started_at",
    "finished_at",
)


def make_run_id(day: date, dataset: str, model: str, seed: int | None = None) -> str:
    """For example ``20270115_imrc_tinynet`` or ``20270115_sim_planonly_s0``."""
    for name, value in (("dataset", dataset), ("model", model)):
        if not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", value):
            raise ValueError(f"{name} must be lowercase letters, digits and underscores")
    run_id = f"{day:%Y%m%d}_{dataset}_{model}"
    if seed is not None:
        if seed < 0:
            raise ValueError("seed must not be negative")
        run_id += f"_s{seed}"
    return run_id


def is_valid_run_id(run_id: str) -> bool:
    return RUN_ID_PATTERN.fullmatch(run_id) is not None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def package_versions(packages: Mapping[str, Sequence[str]] = TRACKED_PACKAGES) -> dict[str, Any]:
    """Installed version of each package, or None when it is not installed."""
    versions: dict[str, Any] = {}
    for name, distributions in packages.items():
        versions[name] = None
        for dist in distributions:
            try:
                versions[name] = metadata.version(dist)
                break
            except metadata.PackageNotFoundError:
                continue
    return versions


def _run(command: Sequence[str], cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            list(command), cwd=cwd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_state(repo_dir: Path) -> tuple[str | None, bool | None]:
    """(commit hash, has uncommitted changes); (None, None) outside a git checkout."""
    if shutil.which("git") is None:
        return None, None
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo_dir)
    if commit is None:
        return None, None
    status = _run(["git", "status", "--porcelain"], cwd=repo_dir)
    return commit, (None if status is None else status != "")


def cpu_model() -> str | None:
    system = platform.system()
    if system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    if system == "Darwin":
        brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    return platform.processor() or None


def gpu_model() -> str | None:
    """GPU name(s) from nvidia-smi, or None without an NVIDIA GPU."""
    if shutil.which("nvidia-smi") is None:
        return None
    names = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return "; ".join(line.strip() for line in names.splitlines()) if names else None


def build_meta(
    run_id: str,
    *,
    protocol: Protocol,
    seed: int | None,
    started_at: str,
    finished_at: str | None,
    repo_dir: Path,
) -> dict[str, Any]:
    if not is_valid_run_id(run_id):
        raise ValueError(f"run_id {run_id!r} does not look like 20270115_imrc_tinynet[_s0]")
    commit, dirty = git_state(repo_dir)
    meta = {
        "run_id": run_id,
        "seed": seed,
        "git_commit": commit,
        "git_dirty": dirty,
        "protocol_version": protocol.version,
        "protocol_digest": protocol.digest,
        "python_version": platform.python_version(),
        "packages": package_versions(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu_model(),
        "gpu": gpu_model(),
        "started_at": started_at,
        "finished_at": finished_at,
    }
    return meta


def write_run_record(run_dir: Path, *, config: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    """Write ``config.yaml`` and ``meta.json`` into ``run_dir`` (created if needed)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / "meta.json").write_text(
        json.dumps(dict(meta), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
