"""Smoke tests: the package imports, and importing the core does not pull in torch."""

import subprocess
import sys
from pathlib import Path

import wingman

SRC_DIR = Path(wingman.__file__).resolve().parents[1]

# Every core module must stay torch-free. Later phases add datasets and sim here.
CORE_MODULES = [
    "wingman",
    "wingman.annotations",
    "wingman.assignment",
    "wingman.baselines",
    "wingman.datasets.aot",
    "wingman.datasets.detfly",
    "wingman.datasets.dronedet",
    "wingman.datasets.imrclab",
    "wingman.datasets.melbourne",
    "wingman.environment",
    "wingman.geometry",
    "wingman.inference",
    "wingman.labels",
    "wingman.metrics",
    "wingman.opencv_camera",
    "wingman.pack",
    "wingman.probe",
    "wingman.protocol",
    "wingman.proximity",
    "wingman.q1",
    "wingman.q1_config",
    "wingman.q1_eval",
    "wingman.remote",
    "wingman.runinfo",
    "wingman.splits",
    "wingman.synth",
    "wingman.weights",
]


def test_package_has_version() -> None:
    assert isinstance(wingman.__version__, str)
    assert wingman.__version__


def test_core_modules_do_not_import_torch() -> None:
    # Run in a fresh interpreter so modules imported by other tests don't interfere.
    code = "\n".join(
        [
            "import importlib, sys",
            f"sys.path.insert(0, {str(SRC_DIR)!r})",
            f"for name in {CORE_MODULES!r}:",
            "    importlib.import_module(name)",
            "print('torch' in sys.modules)",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
