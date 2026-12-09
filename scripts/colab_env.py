"""Record the runtime environment (Python, preinstalled packages, hardware).

Example (Colab):

    python scripts/colab_env.py --results-root /content/drive/MyDrive/wingman/results

Writes ``results/<run_id>/`` with ``config.yaml``, ``meta.json`` and ``env.json``. Reads
package versions from installed metadata; imports nothing heavy. Downloads nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

from wingman.protocol import REPO_ROOT, load_protocol
from wingman.runinfo import (
    TRACKED_PACKAGES,
    build_meta,
    cpu_model,
    make_run_id,
    package_versions,
    utc_now,
    write_run_record,
)

PACKAGES = {
    **TRACKED_PACKAGES,
    "scipy": ("scipy",),
    "pandas": ("pandas",),
    "pillow": ("pillow", "Pillow"),
    "torchvision": ("torchvision",),
    "shapely": ("shapely",),
    "geopandas": ("geopandas",),
    "pyproj": ("pyproj",),
    "pytest": ("pytest",),
}


def memory_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / 1024**2, 1)
    return None


def disk_gb(path: Path) -> dict[str, float] | None:
    """Disk size and free space for ``path`` or its nearest existing parent."""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    return {"total": round(usage.total / 1024**3, 1), "free": round(usage.free / 1024**3, 1)}


def gpus() -> list[str] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()] or None


def environment(disk_paths: list[Path]) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb(),
        "disk_gb": {str(p): disk_gb(p) for p in disk_paths},
        "gpus": gpus(),
        "packages": package_versions(PACKAGES),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record the runtime environment.")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--run-id", help="default: <today>_colab_env")
    parser.add_argument("--disk-path", type=Path, action="append", default=None)
    args = parser.parse_args(argv)

    run_id = args.run_id or make_run_id(date.today(), "colab", "env")
    started = utc_now()
    disk_paths = args.disk_path or [Path.cwd(), args.results_root]
    env = environment(disk_paths)
    meta = build_meta(
        run_id,
        protocol=load_protocol(),
        seed=None,
        started_at=started,
        finished_at=utc_now(),
        repo_dir=REPO_ROOT,
    )
    run_dir = args.results_root / run_id
    write_run_record(
        run_dir,
        config={"script": "scripts/colab_env.py", "disk_paths": [str(p) for p in disk_paths]},
        meta=meta,
    )
    text = json.dumps(env, indent=2, ensure_ascii=False) + "\n"
    (run_dir / "env.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
