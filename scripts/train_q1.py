"""Train the Q1 networks on Colab, one width after the other.

Example (Colab):

    python scripts/train_q1.py --pack-dir /content/wingman_data/imrc \
        --checkpoint-root /content/drive/MyDrive/wingman/checkpoints/q1

Run the same command again after a disconnect: finished widths are skipped and an
unfinished one continues after its last saved epoch.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from wingman.protocol import REPO_ROOT, load_protocol
from wingman.q1_config import DEFAULT_CONFIG_PATH, load_config, run_name
from wingman.runinfo import build_meta, make_run_id, utc_now


def record_session(path: Path, width: int, seed: int) -> None:
    """Append where this session runs: a run may continue on another GPU or commit."""
    sessions = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    sessions.append(
        build_meta(
            make_run_id(date.today(), "imrc", f"tinynet_w{width}_train", seed),
            protocol=load_protocol(),
            seed=seed,
            started_at=utc_now(),
            finished_at=None,
            repo_dir=REPO_ROOT,
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sessions, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args(argv)

    import torch

    from wingman.models.training import stage_weights_name, train

    if not torch.cuda.is_available() and not args.allow_cpu:
        print("No GPU. In Colab: Runtime > Change runtime type > GPU, then run all again.")
        return 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = load_config(args.config)
    for width in config.widths:
        run_dir = args.checkpoint_root / run_name(width, args.seed)
        if (run_dir / stage_weights_name(config.stages[-1].name)).exists():
            print(f"{run_dir.name}: already trained")
            continue
        record_session(run_dir / "sessions.json", width, args.seed)
        train(
            config,
            width=width,
            seed=args.seed,
            pack_dir=args.pack_dir,
            run_dir=run_dir,
            device=device,
        )
        print(f"{run_dir.name}: finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
