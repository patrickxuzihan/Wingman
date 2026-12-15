"""Export the trained Q1 networks, quantize them, and evaluate every variant.

Example (Colab, after scripts/train_q1.py):

    python scripts/evaluate_q1.py --pack-dir /content/wingman_data/imrc \
        --checkpoint-root /content/drive/MyDrive/wingman/checkpoints/q1 \
        --results-root /content/drive/MyDrive/wingman/results

Writes one ``results/<run_id>/`` per model and variant. Float and int8 go through the same
ONNX Runtime code, so their difference comes from quantization alone. Variants that already
have results are skipped, so this can be run again after a disconnect.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from wingman.inference import file_record
from wingman.pack import PackedSplit
from wingman.protocol import REPO_ROOT, Protocol, load_protocol
from wingman.q1_config import (
    DEFAULT_CONFIG_PATH,
    ONNX_FILES,
    Q1Config,
    load_config,
    model_name,
    run_name,
)
from wingman.q1_eval import (
    OnnxQ1Model,
    choose_threshold,
    detect,
    evaluate_split,
    write_predictions,
)
from wingman.runinfo import build_meta, make_run_id, utc_now, write_run_record

TEST_SPLITS = ("test", "test_downwash", "synthetic_test")


def export_variants(
    run_dir: Path, width: int, config: Q1Config, pack_dir: Path, protocol: Protocol
) -> dict[str, Any]:
    """Write the ONNX files of one training run; returns what the results should record."""
    from wingman.models.export import export_float, quantize
    from wingman.models.tinynet import TinyNet, count_parameters, fused_copy
    from wingman.models.training import BEST, load_state, stage_weights_name

    if not (run_dir / stage_weights_name(config.stages[-1].name)).exists():
        raise FileNotFoundError(f"{run_dir} is not fully trained, run scripts/train_q1.py first")
    model = TinyNet(width)
    for variant, weights in (
        ("synthonly", stage_weights_name(config.stages[0].name)),
        ("float", BEST),
    ):
        model.load_state_dict(load_state(run_dir / weights))
        export_float(model, run_dir / ONNX_FILES[variant], protocol.q1_size_wh)
    calibration = PackedSplit(pack_dir, config.quantization.calibration_split)
    frame_ids = quantize(
        run_dir / ONNX_FILES["float"],
        run_dir / ONNX_FILES["int8"],
        calibration,
        config.quantization,
    )
    return {
        "n_parameters": count_parameters(fused_copy(model)),
        "calibration_frame_ids": frame_ids,
    }


def evaluate_variant(
    onnx_path: Path, pack_dir: Path, splits: Sequence[str], protocol: Protocol, out_dir: Path
) -> dict[str, Any]:
    """Pick the threshold on val, then score the test splits with it."""
    model = OnnxQ1Model(onnx_path, protocol.latency)
    val = PackedSplit(pack_dir, "val")
    found = detect(model, val)
    threshold = choose_threshold(val, found, protocol)
    metrics = {"val": evaluate_split(val, found, threshold, protocol)}
    for name in splits:
        pack = PackedSplit(pack_dir, name)
        found = detect(model, pack)
        metrics[name] = evaluate_split(pack, found, threshold, protocol)
        kept = [[d for d in frame if d.score >= threshold] for frame in found]
        write_predictions(out_dir / f"predictions_{name}.csv", pack, kept)
    return {"threshold": threshold, "splits": metrics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    protocol, config = load_protocol(), load_config(args.config)
    for width in config.widths:
        done = {
            variant: any(
                args.results_root.glob(
                    f"*_imrc_{model_name(width, variant)}_s{args.seed}/metrics.json"
                )
            )
            for variant in ONNX_FILES
        }
        if all(done.values()):
            print(f"w{width}: already evaluated")
            continue
        run_dir = args.checkpoint_root / run_name(width, args.seed)
        exported = export_variants(run_dir, width, config, args.pack_dir, protocol)
        for variant, file_name in ONNX_FILES.items():
            # All variants of a width are redone together: a fresh export changes the files.
            started = utc_now()
            run_id = make_run_id(date.today(), "imrc", model_name(width, variant), args.seed)
            out_dir = args.results_root / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            path = run_dir / file_name
            result = evaluate_variant(path, args.pack_dir, TEST_SPLITS, protocol, out_dir)
            meta = build_meta(
                run_id,
                protocol=protocol,
                seed=args.seed,
                started_at=started,
                finished_at=utc_now(),
                repo_dir=REPO_ROOT,
            )
            settings = {
                "script": "scripts/evaluate_q1.py",
                "width": width,
                "variant": variant,
                "seed": args.seed,
                "test_splits": list(TEST_SPLITS),
                "training": config.to_dict(),
            }
            if variant == "int8":
                settings["calibration_frame_ids"] = exported["calibration_frame_ids"]
            write_run_record(out_dir, config=settings, meta=meta)
            training = {
                key: json.loads((run_dir / f"{key}.json").read_text(encoding="utf-8"))
                for key in ("sessions", "history")
            }
            model = {
                "name": model_name(width, variant),
                "width": width,
                "variant": variant,
                "n_parameters": exported["n_parameters"],
                **file_record(path),
            }
            # metrics.json goes last: its presence marks the run as complete.
            for name, data in (("training", training), ("metrics", {"model": model, **result})):
                (out_dir / f"{name}.json").write_text(
                    json.dumps(data, indent=1, allow_nan=False) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
            print(f"Wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
