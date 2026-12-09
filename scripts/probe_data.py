"""Probe one dataset on Colab: list what is there, read small samples, write a summary.

Example (Colab):

    python scripts/probe_data.py imrc \
        --results-root /content/drive/MyDrive/wingman/results \
        --work-dir /content/wingman_data

Writes ``results/<run_id>/`` with ``config.yaml``, ``meta.json`` and ``summary.json``.
Each step records its own error in ``summary.json`` instead of stopping the run, and
every download is capped, so a probe never pulls a whole dataset. Refuses to run
outside Colab unless ``--allow-non-colab`` is given.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.parse
import zipfile
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from wingman import remote
from wingman.datasets import aot, detfly, dronedet, imrclab, melbourne
from wingman.probe import describe_structure, inventory, load_yaml_lenient
from wingman.protocol import REPO_ROOT, Protocol, load_protocol
from wingman.runinfo import build_meta, make_run_id, utc_now, write_run_record

MIB = remote.MIB
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".tif", ".tiff")
OTHER_ARCHIVES = (".tar", ".tar.gz", ".tgz", ".7z", ".rar")


def on_colab() -> bool:
    if "COLAB_RELEASE_TAG" in os.environ:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:  # no "google" package at all
        return False


@contextlib.contextmanager
def step(summary: dict[str, Any], name: str) -> Iterator[dict[str, Any]]:
    """Record a step's result; an exception is stored, not raised."""
    record: dict[str, Any] = {}
    summary["steps"][name] = record
    start = time.monotonic()
    try:
        yield record
        record["ok"] = True
    except Exception as exc:  # a probe must keep going
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=4).splitlines()[-8:]
    finally:
        record["seconds"] = round(time.monotonic() - start, 1)
        status = "ok" if record.get("ok") else f"FAILED ({record.get('error')})"
        print(f"[{name}] {status}", flush=True)


def image_info(data: bytes) -> dict[str, Any]:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return {"format": im.format, "mode": im.mode, "size_wh": list(im.size), "bytes": len(data)}


def image_array(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("L"))


# ---------------------------------------------------------------------------
# IMRCLab
# ---------------------------------------------------------------------------


def probe_imrc(summary: dict, work: Path, args: argparse.Namespace, protocol: Protocol) -> None:
    with step(summary, "share_page") as rec:
        rec.update(remote.url_info(imrclab.SHARE_URL))

    listing, base, headers = None, "", {}
    with step(summary, "list_share") as rec:
        failures = []
        for url, auth in remote.nextcloud_share_endpoints(imrclab.SHARE_HOST, imrclab.SHARE_TOKEN):
            try:
                listing = remote.webdav_walk(url, auth, max_requests=args.max_list_requests)
                base, headers = url, auth
                break
            except Exception as exc:
                failures.append(f"{url}: {type(exc).__name__}: {exc}")
        rec["failed_endpoints"] = failures
        if listing is None:
            raise RuntimeError("no WebDAV endpoint answered")
        rec["endpoint"] = base
        rec["complete"] = listing["complete"]
        rec["requests"] = listing["requests"]
        rec["dirs"] = listing["dirs"][:100]
        rec["inventory"] = inventory(listing["files"])
    if listing is None:
        return

    def file_url(rel: str) -> str:
        return base.rstrip("/") + "/" + urllib.parse.quote(rel)

    files = listing["files"]
    label_texts: list[tuple[str, str]] = []

    with step(summary, "label_files_in_share") as rec:
        found = [(p, s) for p, s in files if PurePosixPath(p).name == imrclab.LABEL_FILE_NAME]
        rec["found"] = [{"path": p, "bytes": s} for p, s in found]
        for path, size in found[: args.max_label_files]:
            if size is not None and size > args.max_label_bytes:
                rec.setdefault("skipped_too_large", []).append(path)
                continue
            data = remote.fetch_bytes(
                file_url(path), headers=headers, max_bytes=args.max_label_bytes
            )
            label_texts.append((path, data.decode("utf-8")))

    with step(summary, "images_in_share") as rec:
        images = [(p, s) for p, s in files if p.lower().endswith(IMAGE_EXTENSIONS)]
        rec["n_images"] = len(images)
        rec["samples"] = []
        for path, size in images[: args.max_images]:
            if size is not None and size > args.max_image_bytes:
                continue
            data = remote.fetch_bytes(
                file_url(path), headers=headers, max_bytes=args.max_image_bytes
            )
            rec["samples"].append({"path": path, **image_info(data)})

    with step(summary, "archives") as rec:
        zips = sorted(
            ((p, s) for p, s in files if p.lower().endswith(".zip")), key=lambda x: x[1] or 0
        )
        rec["zip_files"] = [{"path": p, "bytes": s} for p, s in zips]
        rec["other_archives"] = [
            {"path": p, "bytes": s} for p, s in files if p.lower().endswith(OTHER_ARCHIVES)
        ]
        rec["zips"] = {}
        for path, size in zips[: args.max_zips]:
            reader = remote.http_range_reader(file_url(path), headers)
            entry: dict[str, Any] = {"bytes": size}
            with zipfile.ZipFile(reader) as zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                entry["inventory"] = inventory((i.filename, i.file_size) for i in infos)
                entry["images"] = []
                for info in infos:
                    name = PurePosixPath(info.filename).name
                    if name == imrclab.LABEL_FILE_NAME and len(label_texts) < args.max_label_files:
                        if info.file_size <= args.max_label_bytes:
                            label_texts.append((f"{path}!{info.filename}", zf.read(info).decode()))
                        else:
                            entry.setdefault("labels_too_large", []).append(info.filename)
                    elif (
                        name.lower().endswith(IMAGE_EXTENSIONS)
                        and len(entry["images"]) < args.max_images
                        and info.file_size <= args.max_image_bytes
                    ):
                        entry["images"].append({"name": info.filename, **image_info(zf.read(info))})
            entry["bytes_fetched"] = reader.bytes_fetched
            rec["zips"][path] = entry

    with step(summary, "analyze_labels") as rec:
        if not label_texts:
            rec["note"] = f"no {imrclab.LABEL_FILE_NAME} found"
        for source, text in label_texts:
            data, unsupported = load_yaml_lenient(text)
            frames, skipped = imrclab.to_frame_annotations(data)
            rec[source] = {
                "chars": len(text),
                "unsupported_yaml_tags": unsupported,
                "structure": describe_structure(data, max_keys=6, max_depth=6),
                "analysis": imrclab.analyze_labels(
                    data,
                    distance_edges=protocol.bins.q1_distance_m,
                    size_edges=protocol.bins.q2_size_px,
                ),
                "adapter": {
                    "frames": len(frames),
                    "drones": sum(len(f.drones) for f in frames),
                    "skipped": skipped,
                },
            }


# ---------------------------------------------------------------------------
# AOT
# ---------------------------------------------------------------------------


def probe_aot(summary: dict, work: Path, args: argparse.Namespace, protocol: Protocol) -> None:
    part = args.aot_part
    with step(summary, "list_top_level") as rec:
        top = remote.s3_list(aot.BUCKET, "")
        rec["prefixes"] = top["prefixes"]
        rec["objects"] = [{"key": k, "bytes": s} for k, s in top["objects"][:20]]
        if part is None and top["prefixes"]:
            part = top["prefixes"][0]
        rec["chosen_part"] = part
    if part is None:
        return
    part = part if part.endswith("/") else part + "/"

    with step(summary, "list_imagesets") as rec:
        listing = remote.s3_list(aot.BUCKET, part + "ImageSets/", max_pages=args.max_list_pages)
        rec["objects"] = [{"key": k, "bytes": s} for k, s in listing["objects"]]

    with step(summary, "list_flights") as rec:
        flights = remote.s3_list(aot.BUCKET, part + "Images/", max_pages=args.max_list_pages)
        rec["flight_prefixes_listed"] = len(flights["prefixes"])
        rec["more_not_listed"] = flights["truncated"]
        rec["sample"] = flights["prefixes"][:5]

    rows: list[dict[str, Any]] = []
    with step(summary, "groundtruth_csv_sample") as rec:
        url = remote.s3_object_url(aot.BUCKET, part + aot.GROUNDTRUTH_CSV)
        raw = remote.fetch_prefix(url, args.csv_sample_bytes)
        text = raw.decode("utf-8", "replace")
        rec["bytes_read"] = len(raw)
        rec["analysis"] = aot.analyze_groundtruth_csv(
            text,
            distance_edges=protocol.bins.q2_distance_m,
            size_edges=protocol.bins.q2_size_px,
        )
        _, rows = aot.read_rows(text)

    if not rows:
        with step(summary, "groundtruth_json_prefix") as rec:
            url = remote.s3_object_url(aot.BUCKET, part + "ImageSets/groundtruth.json")
            rec["first_chars"] = remote.fetch_prefix(url, 65536).decode("utf-8", "replace")[:4000]

    with step(summary, "image_check") as rec:
        chosen = aot.rows_for_image_check(rows, args.max_images)
        rec["checked"] = []
        for row in chosen:
            key = f"{part}Images/{row['flight_id']}/{row['img_name']}"
            data = remote.fetch_bytes(
                remote.s3_object_url(aot.BUCKET, key), max_bytes=args.max_image_bytes
            )
            box = aot.box_from_row(row)
            assert box is not None
            rec["checked"].append(
                {
                    "key": key,
                    **image_info(data),
                    "box_first_second_w_h": list(box),
                    "contrast": aot.compare_box_orders(image_array(data), box),
                }
            )
        votes = {"as_x_y": 0, "as_y_x": 0, "undecided": 0}
        for item in rec["checked"]:
            a, b = item["contrast"]["as_x_y"], item["contrast"]["as_y_x"]
            if a is not None and (b is None or a > b):
                votes["as_x_y"] += 1
            elif b is not None and (a is None or b > a):
                votes["as_y_x"] += 1
            else:
                votes["undecided"] += 1
        rec["box_order_votes"] = votes
        if not chosen:
            rec["note"] = "no rows with flight_id, img_name and a box in the CSV sample"


# ---------------------------------------------------------------------------
# Det-Fly
# ---------------------------------------------------------------------------


def probe_detfly(summary: dict, work: Path, args: argparse.Namespace, protocol: Protocol) -> None:
    for name, url in detfly.LINKS.items():
        with step(summary, name) as rec:
            rec["url"] = url
            rec["plain"] = remote.url_info(url)
            variant = detfly.direct_download_variant(url)
            if variant:
                rec["download_1"] = remote.url_info(variant)


# ---------------------------------------------------------------------------
# NPS-Drones / FL-Drones
# ---------------------------------------------------------------------------


def probe_npsfl(summary: dict, work: Path, args: argparse.Namespace, protocol: Protocol) -> None:
    repo_dir = work / "Drone-Detection"
    with step(summary, "clone_annotation_repo") as rec:
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        subprocess.run(
            ["git", "clone", "--depth", "1", dronedet.REPO_URL, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, check=True
        )
        rec["commit"] = commit.stdout.strip()
        rec["inventory"] = inventory(
            (p.relative_to(repo_dir).as_posix(), p.stat().st_size)
            for p in repo_dir.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(repo_dir).parts
        )

    for name, rel in dronedet.ANNOTATION_DIRS.items():
        with step(summary, f"annotations_{name}") as rec:
            folder = repo_dir.joinpath(*rel.split("/"))
            texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))}
            rec.update(dronedet.analyze_annotations(texts, size_edges=protocol.bins.q2_size_px))

    with step(summary, "video_links") as rec:
        for label, url in (("nps", args.nps_video_url), ("fl", args.fl_video_url)):
            rec[label] = remote.url_info(url) if url else "no URL given"


# ---------------------------------------------------------------------------
# City of Melbourne
# ---------------------------------------------------------------------------


def probe_melbourne(
    summary: dict, work: Path, args: argparse.Namespace, protocol: Protocol
) -> None:
    footprints = melbourne.FOOTPRINTS_2023
    with step(summary, "footprints_2023_meta") as rec:
        rec.update(
            melbourne.summarize_dataset_meta(remote.fetch_json(melbourne.dataset_url(footprints)))
        )

    with step(summary, "footprints_2023_exports") as rec:
        rec["response"] = remote.fetch_json(melbourne.exports_url(footprints))

    with step(summary, "footprints_2023_sample") as rec:
        url = melbourne.export_url(footprints, "geojson", limit=args.geojson_limit)
        rec["url"] = url
        rec.update(melbourne.summarize_geojson(remote.fetch_json(url, max_bytes=64 * MIB)))

    for label, query in (
        ("search_development_activity", "development activity model"),
        ("search_building_footprints", "building footprints"),
    ):
        with step(summary, label) as rec:
            reply = remote.fetch_json(melbourne.search_url(query))
            ids = [r.get("dataset_id") for r in reply.get("results", []) if isinstance(r, dict)]
            rec["dataset_ids"] = ids
            rec["datasets"] = {}
            for dataset_id in ids[:6]:
                meta = melbourne.summarize_dataset_meta(
                    remote.fetch_json(melbourne.dataset_url(dataset_id))
                )
                rec["datasets"][dataset_id] = {k: v for k, v in meta.items() if k != "fields"} | {
                    "field_names": [f["name"] for f in meta.get("fields", [])]
                }


PROBES: dict[str, Callable[[dict, Path, argparse.Namespace, Protocol], None]] = {
    "imrc": probe_imrc,
    "aot": probe_aot,
    "detfly": probe_detfly,
    "npsfl": probe_npsfl,
    "melbourne": probe_melbourne,
}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(PROBES))
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data" / "probe")
    parser.add_argument("--run-id", help="default: <today>_<dataset>_probe")
    parser.add_argument("--allow-non-colab", action="store_true")
    parser.add_argument("--max-list-requests", type=int, default=300)
    parser.add_argument("--max-list-pages", type=int, default=5)
    parser.add_argument("--max-label-files", type=int, default=4)
    parser.add_argument("--max-label-bytes", type=int, default=256 * MIB)
    parser.add_argument("--max-zips", type=int, default=6)
    parser.add_argument("--max-images", type=int, default=6)
    parser.add_argument("--max-image-bytes", type=int, default=20 * MIB)
    parser.add_argument("--csv-sample-bytes", type=int, default=32 * MIB)
    parser.add_argument("--aot-part", help="top-level bucket folder; default: the first one")
    parser.add_argument("--geojson-limit", type=int, default=500)
    parser.add_argument("--nps-video-url")
    parser.add_argument("--fl-video-url")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not on_colab() and not args.allow_non_colab:
        print("This probe downloads data samples and is meant for Colab. Refusing to run here.")
        return 2
    protocol = load_protocol()
    run_id = args.run_id or make_run_id(date.today(), args.dataset, "probe")
    work = args.work_dir / args.dataset
    work.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    summary: dict[str, Any] = {"dataset": args.dataset, "run_id": run_id, "steps": {}}
    PROBES[args.dataset](summary, work, args, protocol)

    meta = build_meta(
        run_id,
        protocol=protocol,
        seed=None,
        started_at=started,
        finished_at=utc_now(),
        repo_dir=REPO_ROOT,
    )
    config = {
        "script": "scripts/probe_data.py",
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    run_dir = args.results_root / run_id
    write_run_record(run_dir, config=config, meta=meta)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    failed = [name for name, rec in summary["steps"].items() if not rec.get("ok")]
    print(f"\nWrote {run_dir}")
    print(f"Steps: {len(summary['steps'])}, failed: {failed or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
