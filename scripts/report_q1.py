"""Tables and figures for Q1, built only from files under ``results/``. Runs locally.

    python scripts/report_q1.py

Writes ``figures/q1_tables.md`` and ``figures/q1_*.png``. For every model the newest
evaluation is used, together with the newest latency run. Results that break a sanity
check are still shown, and the problem is listed at the top of the tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# This script runs on a computer where the package is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wingman.labels import ALL_LABELS  # noqa: E402
from wingman.protocol import REPO_ROOT  # noqa: E402

REAL_SPLITS = {"test": "Same scenarios, unseen flights", "test_downwash": "Unseen scenario"}
ALL_SPLITS = {**REAL_SPLITS, "synthetic_test": "Synthetic images"}

# Validated for colour-vision deficiency on a white surface, all pairs.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
VARIANT_STYLE = {"float": (BLUE, "o"), "int8": (ORANGE, "s")}
WIDTH_STYLE = ((BLUE, "o"), (ORANGE, "s"), (AQUA, "^"))


def newest_runs(results_root: Path, patterns: Sequence[str]) -> list[dict[str, Any]]:
    """Newest evaluation per model, with its latency when the exact same file was timed."""
    latency_files = sorted(results_root.glob("*_imrc_q1_latency_*/latency.json"))
    timed = {}
    if latency_files:
        rows = json.loads(latency_files[-1].read_text(encoding="utf-8"))["models"]
        timed = {r["onnx_sha256"]: r | {"run_id": latency_files[-1].parent.name} for r in rows}
    newest: dict[str, dict[str, Any]] = {}
    for path in sorted(p for pattern in patterns for p in results_root.glob(pattern)):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["run_id"] = path.parent.name
        run["latency"] = timed.get(run["model"]["onnx_sha256"])
        newest[run["model"]["name"]] = run  # run ids start with the date, so later wins
    return list(newest.values())


def load_runs(results_root: Path) -> list[dict[str, Any]]:
    runs = newest_runs(results_root, ["*_imrc_tinynet_*/metrics.json"])
    return sorted(runs, key=lambda r: (r["model"]["width"], r["model"]["variant"]))


def load_baselines(results_root: Path) -> list[dict[str, Any]]:
    patterns = [f"*_imrc_{method}_*/metrics.json" for method in ("yolo", "locanet")]
    return sorted(newest_runs(results_root, patterns), key=lambda r: r["model"]["name"])


def overall(run: dict[str, Any], split: str) -> dict[str, Any]:
    return run["splits"][split]["overall"]


def position_error(run: dict[str, Any], split: str, statistic: str = "mean") -> float | None:
    return overall(run, split)["errors"]["position_m"][statistic]


def sanity_problems(runs: Sequence[dict[str, Any]]) -> list[str]:
    """Results that should not be trusted before someone has looked into them."""
    problems = []
    digests = {overall(r, s)["protocol_digest"] for r in runs for s in REAL_SPLITS}
    if len(digests) > 1:
        problems.append("The runs used different versions of the evaluation protocol.")
    by_key = {(r["model"]["width"], r["model"]["variant"]): r for r in runs}
    for run in runs:
        name, width, variant = (run["model"][k] for k in ("name", "width", "variant"))
        if variant in VARIANT_STYLE and run["latency"] is None:
            problems.append(f"{name}: no latency for this exact model file.")
        for split in REAL_SPLITS:
            bins = [b for b in overall(run, split)["errors_by_distance"]["position_m"]]
            filled = [b for b in bins if b["count"] >= 30]
            if len(filled) >= 2 and filled[-1]["mean"] < filled[0]["mean"]:
                problems.append(f"{name}, {split}: far drones are located better than near ones.")
            reference = by_key.get((width, "float"))
            if variant != "int8" or reference is None:
                continue
            a, b = position_error(run, split), position_error(reference, split)
            if a is not None and b is not None and a < 0.95 * b:
                problems.append(f"{name}, {split}: int8 is clearly better than float.")
    return problems


def baseline_problems(baselines: Sequence[dict[str, Any]]) -> list[str]:
    """Weights trained on synthetic images must work on synthetic images. If they do not,
    they were probably loaded or decoded wrongly, and no comparison is fair."""
    problems = []
    for run in baselines:
        name = run["model"]["name"]
        recall = overall(run, "synthetic_test")["detection"]["recall"]
        if ("blender" in name or "synth" in name) and (recall or 0) < 0.5:
            problems.append(f"{name}: recall {recall} on synthetic images, check how it is loaded.")
    return problems


def cell(value: float | None, pattern: str = "{:.3f}") -> str:
    return "n/a" if value is None else pattern.format(value)


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(r) + " |" for r in rows)]) + "\n"


def main_table(runs: Sequence[dict[str, Any]], split: str) -> str:
    rows = []
    for run in runs:
        model, result, latency = run["model"], overall(run, split), run["latency"]
        rows.append(
            [
                model["name"],
                f"{model['n_parameters']:,}",
                f"{model['onnx_bytes'] / 1024:.0f}",
                cell(latency and latency["median_ms"], "{:.2f}"),
                cell(latency and latency["p90_ms"], "{:.2f}"),
                cell(result["detection"]["precision"]),
                cell(result["detection"]["recall"]),
                cell(position_error(run, split)),
                cell(position_error(run, split, "median")),
                cell(result["configuration"]["accuracy"]),
                cell(result["configuration"]["macro_f1"]),
            ]
        )
    header = [
        "Model", "Parameters", "File (KB)", "Median (ms)", "p90 (ms)", "Precision", "Recall",
        "Mean error (m)", "Median error (m)", "Configuration accuracy", "Macro F1",
    ]  # fmt: skip
    return table(header, rows)


def quantization_table(runs: Sequence[dict[str, Any]], split: str) -> str:
    """Change from float to int8, per width."""
    by_key = {(r["model"]["width"], r["model"]["variant"]): r for r in runs}
    rows = []
    for width in sorted({w for w, _ in by_key}):
        a, b = by_key.get((width, "float")), by_key.get((width, "int8"))
        if a is None or b is None:
            continue

        def change(get, pattern="{:+.3f}", a=a, b=b):
            x, y = get(a), get(b)
            return "n/a" if x is None or y is None else pattern.format(y - x)

        speedup = None
        if a["latency"] and b["latency"]:
            speedup = a["latency"]["median_ms"] / b["latency"]["median_ms"]
        rows.append(
            [
                str(width),
                change(lambda r: position_error(r, split)),
                change(lambda r: overall(r, split)["detection"]["recall"]),
                change(lambda r: overall(r, split)["configuration"]["accuracy"]),
                cell(speedup, "{:.2f}x"),
                f"{b['model']['onnx_bytes'] / a['model']['onnx_bytes']:.2f}x",
            ]
        )
    header = [
        "Width",
        "Mean error (m)",
        "Recall",
        "Configuration accuracy",
        "Speed-up",
        "File size",
    ]
    return table(header, rows)


def distance_table(runs: Sequence[dict[str, Any]], split: str) -> str:
    bins = [b["bin"] for b in overall(runs[0], split)["errors_by_distance"]["position_m"]]
    rows = []
    for run in runs:
        entries = overall(run, split)["errors_by_distance"]["position_m"]
        rows.append([run["model"]["name"], *(f"{cell(b['mean'])} ({b['count']})" for b in entries)])
    return table(["Model", *(f"{b} m" for b in bins)], rows)


def write_tables(
    path: Path,
    runs: Sequence[dict[str, Any]],
    baselines: Sequence[dict[str, Any]],
    problems: Sequence[str],
) -> None:
    parts = [
        "# Q1 results: relative position at close range (IMRCLab)\n",
        "Generated by `scripts/report_q1.py` from the runs listed at the end. Errors are for "
        "detected drones only, so read them together with recall.\n",
        "## Checks\n",
        "\n".join(f"- {p}" for p in problems or ["No problem found."]) + "\n",
    ]
    for split, title in ALL_SPLITS.items():
        parts += [f"## {title} (`{split}`)\n", main_table(runs, split)]
    if baselines:
        ours = [r for r in runs if r["model"]["variant"] == "float"]
        parts += [
            "## Published baselines\n",
            "The dataset authors' weights, scored with the same protocol. They trained on frames "
            "of the random and teleoperated flights, which include flights of `test`, so only "
            "`test_downwash` is unseen by every model.\n",
        ]
        for split, title in ALL_SPLITS.items():
            parts += [f"### {title} (`{split}`)\n", main_table([*baselines, *ours], split)]
    for split, title in REAL_SPLITS.items():
        parts += [f"## int8 minus float: {title.lower()}\n", quantization_table(runs, split)]
    for split, title in REAL_SPLITS.items():
        parts += [
            f"## Mean error by distance, with the number of drones: {title.lower()}\n",
            distance_table([*runs, *baselines], split),
        ]
    used = [*runs, *baselines]
    sources = {r["run_id"] for r in used} | {r["latency"]["run_id"] for r in used if r["latency"]}
    parts += ["## Sources\n", "\n".join(f"- `results/{s}`" for s in sorted(sources)) + "\n"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8", newline="\n")


# --- figures ---------------------------------------------------------------------


def style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def line(ax, x, y, color: str, marker: str, label: str) -> None:
    ax.plot(
        x, y, color=color, marker=marker, label=label, linewidth=2, markersize=8,
        markeredgecolor="white", markeredgewidth=1.5,
    )  # fmt: skip


def save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_accuracy(path: Path, runs: Sequence[dict[str, Any]], split: str, title: str) -> None:
    """Error and recall against model size and against latency, float and int8."""
    import matplotlib.pyplot as plt

    columns = (
        ("Parameters", lambda r: r["model"]["n_parameters"]),
        (
            "Median latency (ms), one CPU thread",
            lambda r: r["latency"] and r["latency"]["median_ms"],
        ),
    )
    measures = (
        ("Mean position error (m)", lambda r: position_error(r, split)),
        ("Recall", lambda r: overall(r, split)["detection"]["recall"]),
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.2), sharex="col", sharey="row")
    for row, (ylabel, get_y) in enumerate(measures):
        for col, (xlabel, get_x) in enumerate(columns):
            ax = axes[row, col]
            for variant, (color, marker) in VARIANT_STYLE.items():
                points = [
                    (get_x(r), get_y(r), r["model"]["width"])
                    for r in runs
                    if r["model"]["variant"] == variant
                ]
                points = sorted(p for p in points if p[0] is not None and p[1] is not None)
                if not points:
                    continue
                line(ax, [p[0] for p in points], [p[1] for p in points], color, marker, variant)
                if row == 0 and col == 1:
                    for x, y, width in points:
                        ax.annotate(
                            f"w{width}", (x, y), xytext=(7, 5), textcoords="offset points",
                            fontsize=8, color=MUTED,
                        )  # fmt: skip
            style(ax, xlabel=xlabel if row else "", ylabel="" if col else ylabel)
            if col == 0:
                sizes = sorted({(r["model"]["n_parameters"], r["model"]["width"]) for r in runs})
                ax.set_xscale("log")
                ax.minorticks_off()
                ax.set_xticks([n for n, _ in sizes], [f"{n:,}\n(w{width})" for n, width in sizes])
    axes[0, 0].set_ylim(0, axes[0, 0].get_ylim()[1] * 1.08)
    axes[1, 0].set_ylim(0, 1.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Accuracy against size and latency. {title}", x=0.02, ha="left", color=INK)
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, labelcolor=INK)
    fig.tight_layout()
    save(fig, path)


def plot_error_by_distance(path: Path, runs: Sequence[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    chosen = [r for r in runs if r["model"]["variant"] == "int8"][: len(WIDTH_STYLE)]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for ax, (split, title) in zip(axes, REAL_SPLITS.items(), strict=True):
        labels: list[str] = []
        for run, (color, marker) in zip(chosen, WIDTH_STYLE, strict=False):
            bins = overall(run, split)["errors_by_distance"]["position_m"]
            labels = [b["bin"] for b in bins]
            y = [np.nan if b["mean"] is None else b["mean"] for b in bins]
            line(ax, range(len(bins)), y, color, marker, f"w{run['model']['width']}")
        ax.set_xticks(range(len(labels)), labels)
        style(ax, title, "True distance (m)", "Mean position error (m)" if ax is axes[0] else "")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Error by distance, int8 models", x=0.02, ha="left", color=INK)
    fig.legend(handles, labels, loc="upper right", ncols=3, frameon=False, labelcolor=INK)
    fig.tight_layout()
    save(fig, path)


def plot_confusion(path: Path, run: dict[str, Any]) -> None:
    """Row-normalised confusion matrices with the counts written in the cells."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE])
    names = [name.replace("_", " ") for name in ALL_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    for ax, (split, title) in zip(axes, REAL_SPLITS.items(), strict=True):
        counts = np.array(overall(run, split)["configuration"]["confusion_matrix"])
        counts = counts[: len(ALL_LABELS) - 1]  # no true neighbour here is labelled "far"
        share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap=blues, vmin=0, vmax=1, aspect="auto")
        for (i, j), n in np.ndenumerate(counts):
            if n:
                color = "white" if share[i, j] > 0.6 else INK
                ax.text(j, i, str(n), ha="center", va="center", fontsize=8, color=color)
        style(ax, title, "Predicted", "True" if ax is axes[0] else "")
        ax.grid(False)
        ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(names)) - 0.5, minor=True)
        ax.grid(which="minor", color=GRID, linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names) - 1), names[:-1])
    fig.suptitle(
        f"Configuration of detected drones, {run['model']['name']}. "
        "Numbers are drones, shade is the share of the row.",
        x=0.02, ha="left", fontsize=11, color=INK,
    )  # fmt: skip
    fig.tight_layout()
    save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    args = parser.parse_args(argv)
    runs = load_runs(args.results_root)
    if not runs:
        print(f"No Q1 results in {args.results_root}")
        return 1

    import matplotlib

    matplotlib.use("Agg")
    baselines = load_baselines(args.results_root)
    problems = sanity_problems(runs) + baseline_problems(baselines)
    write_tables(args.out_dir / "q1_tables.md", runs, baselines, problems)
    for split, title in REAL_SPLITS.items():
        plot_accuracy(args.out_dir / f"q1_accuracy_{split}.png", runs, split, title)
    int8 = [r for r in runs if r["model"]["variant"] == "int8"]
    if int8:
        plot_error_by_distance(args.out_dir / "q1_error_by_distance.png", runs)
        plot_confusion(args.out_dir / "q1_confusion.png", int8[-1])
    for problem in problems:
        print(f"CHECK: {problem}")
    print(f"Wrote the Q1 report to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
