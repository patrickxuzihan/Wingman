"""Time every exported Q1 model in one session, so that the numbers are comparable.

Includes the published baselines when scripts/evaluate_baselines_q1.py has exported them.

Example (Colab, after scripts/evaluate_q1.py):

    python scripts/latency_q1.py \
        --checkpoint-root /content/drive/MyDrive/wingman/checkpoints/q1 \
        --results-root /content/drive/MyDrive/wingman/results
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from wingman.inference import file_record, measure_latency
from wingman.protocol import REPO_ROOT, load_protocol
from wingman.q1_config import DEFAULT_CONFIG_PATH, ONNX_FILES, load_config, model_name, run_name
from wingman.runinfo import build_meta, make_run_id, utc_now, write_run_record

TIMED_VARIANTS = ("float", "int8")  # synthonly has the same graph as float


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    protocol, config = load_protocol(), load_config(args.config)
    started = utc_now()
    models = [
        (
            {"name": model_name(width, variant), "width": width, "variant": variant},
            args.checkpoint_root / run_name(width, args.seed) / ONNX_FILES[variant],
        )
        for width in config.widths
        for variant in TIMED_VARIANTS
    ]
    models += [
        ({"name": path.stem, "variant": "published"}, path)
        for path in sorted((args.checkpoint_root / "baselines").glob("*.onnx"))
    ]
    rows = []
    for row, path in models:
        row |= file_record(path) | measure_latency(path, protocol.latency, protocol.q1_size_wh)
        rows.append(row)
        print(f"{row['name']}: {row['median_ms']:.2f} ms", flush=True)

    run_id = make_run_id(date.today(), "imrc", "q1_latency", args.seed)
    meta = build_meta(
        run_id,
        protocol=protocol,
        seed=args.seed,
        started_at=started,
        finished_at=utc_now(),
        repo_dir=REPO_ROOT,
    )
    out_dir = args.results_root / run_id
    settings = {"script": "scripts/latency_q1.py", "seed": args.seed, "widths": [*config.widths]}
    write_run_record(out_dir, config=settings, meta=meta)
    (out_dir / "latency.json").write_text(
        json.dumps({"models": rows}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
