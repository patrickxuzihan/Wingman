"""Smoke tests: the package imports, and importing the core does not pull in torch."""

import subprocess
import sys
from pathlib import Path

import wingman

SRC_DIR = Path(wingman.__file__).resolve().parents[1]

# Every core module must stay torch-free. Phase 0a adds geometry, labels, proximity,
# metrics, protocol, synth and runinfo here; later phases add datasets and sim.
CORE_MODULES = ["wingman"]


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
