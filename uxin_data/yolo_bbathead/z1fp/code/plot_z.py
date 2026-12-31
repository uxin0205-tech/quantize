"""Matplotlib panels and separate numerical tables from the public CSV files."""

import csv
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
DEST = HERE.parent
PREVIEW = DEST.parents[2] / ".work/z1fp/preview"
INK = "#23384c"
GREEN = "#00785f"
VIOLET = "#7545ac"
BASE = "#5d7280"
BITS = [7, 6, 5, 4]
LABELS = {"ball_AP": "Ball AP", "bat_AP": "Bat AP"}
FIXED = " (fixed Backbone C6, Neck H5, Person Head C7)"
SERIES = [("C", "base"), ("C", "Z1FP"), ("H", "base"), ("H", "Z1FP")]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.hashsalt": "bbat-head-z1fp",
    }
)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def bands(ax, metric, values):
    # Keep all 4-bit data. A single // distinguishes the two scales.
    if metric == "ball_AP":
        lower = (65.14, 66.63, 0.4, 0.1)
        upper = (67.46, 68.31, 0.10, 0.02)
    else:
        lower = (76.5, 78.51, 0.5, 0.1)
        upper = (78.83, 79.94, 0.10, 0.02)
    positions = [0.0, 0.25, 0.3, 1.0]
    limits = [*lower[:2], *upper[:2]]
    assert all(
        sum(lo < val < hi for lo, hi, *_ in (lower, upper)) == 1 for val in values
    )
    major = []
    minor = []
    for lo, hi, step, sub in (lower, upper):
        major.extend(np.arange(math.ceil(lo / step), math.floor(hi / step) + 1) * step)
        minor.extend(np.arange(math.ceil(lo / sub), math.floor(hi / sub) + 1) * sub)
    ax.set_yscale(
        "function",
        functions=(
            lambda x: np.interp(x, limits, positions),
            lambda x: np.interp(x, positions, limits),
        ),
    )
    ax.set_ylim(limits[0], limits[-1])
    ax.set_yticks(major, [f"{v:.1f}" for v in major])
    ax.set_yticks(minor, minor=True)
    ax.spines["left"].set_visible(False)
    for a, b in ((0, 0.258), (0.292, 1.0)):
        ax.plot(
            [0, 0], [a, b], color=INK, transform=ax.transAxes, clip_on=False, lw=0.85
        )
    for y in (0.267, 0.284):
        ax.plot(
            [-0.012, 0.012],
            [y - 0.006, y + 0.006],
            color=INK,
            transform=ax.transAxes,
            clip_on=False,
            lw=1.3,
        )
    assert np.allclose(
        np.interp(np.interp(values, limits, positions), positions, limits), values
    )


def ap_panel(data, mirror=False):
    view = "mirror_" if mirror else ""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.8))
    fig.subplots_adjust(top=0.793, bottom=0.135, left=0.065, right=0.975, wspace=0.19)
    view_name = "Flipped Images" if mirror else "Original Images"
    fig.suptitle(
        f"Ball and Bat AP on {view_name}{FIXED}",
        fontsize=17,
        weight="bold",
        y=0.973,
    )
    for ax, (field, label) in zip(axes, LABELS.items(), strict=True):
        values = []
        for method, cal in SERIES:
            color = GREEN if method == "C" else VIOLET
            adjusted = cal == "Z1FP"
            series = [float(data[method, b, cal][view + field]) for b in BITS]
            values.extend(series)
            ax.plot(
                BITS,
                series,
                marker="s" if method == "C" else "D",
                color=color,
                ms=6,
                mfc=color if adjusted else "white",
                mec=color,
                mew=1.6,
                linestyle=(0, (4, 2.5)) if adjusted else "-",
                lw=2.1 if adjusted else 1.7,
                label=method + (" + Z1FP" if adjusted else ""),
                zorder=3 if adjusted else 2,
            )
        ax.set_title(label, pad=11, fontsize=14, weight="bold")
        ax.set_xlim(7.16, 3.84)
        ax.set_xticks(BITS, [str(b) + "b" for b in BITS])
        ax.set_xlabel("Ball & Bat Head weight precision", labelpad=8)
        if field == "ball_AP":
            ax.set_ylabel("AP (IoU 0.50–0.95)", labelpad=8)
        if not mirror:
            bands(ax, field, values)
        else:
            step = (
                0.1 if np.ptp(values) < 1.55 else 0.2 if np.ptp(values) < 3.2 else 0.4
            )
            ax.set_ylim(min(values) - step * 0.7, max(values) + step * 0.7)
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.yaxis.set_minor_locator(MultipleLocator(step / 5))
        ax.grid(axis="y", color="#d6dfe5", lw=0.7)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_axisbelow(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.924),
        ncol=4,
        frameon=False,
        handlelength=3.0,
    )
    note = "A8     ·     INT16 lookup tables     ·     BBAT development set, 600 images"
    if mirror:
        note += "     ·     Horizontal flip"
    if not mirror:
        note += "     ·     //  Y-axis break"
    fig.text(0.5, 0.022, note, ha="center", color=BASE, fontsize=10)
    return fig


def person(data):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.11, right=0.95, top=0.79, bottom=0.19)
    fig.suptitle(
        "Person AP" + FIXED,
        fontsize=18,
        weight="bold",
        y=0.97,
    )
    for prefix, view, color, style in [
        ("", "Original", GREEN, "-o"),
        ("mirror_", "Horizontal flip", VIOLET, "--s"),
    ]:
        values = {float(item[prefix + "person_AP"]) for item in data.values()}
        assert len(values) == 1
        ax.plot(BITS, [values.pop()] * 4, style, color=color, label=view, ms=5, lw=1.7)
    ax.set_xlim(7.16, 3.84)
    ax.set_xticks(BITS, [str(b) + "b" for b in BITS])
    ax.set_ylim(58, 61.25)
    ax.set_xlabel("Ball & Bat Head weight precision", labelpad=8)
    ax.set_ylabel("AP (IoU 0.50–0.95)")
    ax.grid(axis="y", color="#d6dfe5", lw=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.21), frameon=False, ncol=2)
    fig.text(
        0.5,
        0.035,
        "All 16 configurations overlap     ·     COCO development subset, 384 images",
        ha="center",
        color=BASE,
    )
    return fig


def intervals(data, ci):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2))
    fig.subplots_adjust(left=0.08, right=0.97, wspace=0.18, top=0.79, bottom=0.17)
    fig.suptitle(
        "AP Change after Z1FP Calibration" + FIXED, fontsize=17, y=0.966, weight="bold"
    )
    fig.text(
        0.5,
        0.865,
        "Original images     ·     Each point compares a head with its own uncalibrated weights",
        ha="center",
        fontsize=11,
    )
    for ax, (field, title) in zip(axes, LABELS.items(), strict=True):
        order = [data[m, b, "Z1FP"] for b in BITS for m in ("C", "H")]
        for y, row in enumerate(order):
            r = next(
                v
                for v in ci
                if v["view"] == "dev"
                and v["run"] == row["run"]
                and v["ref"] == row["parent"]
                and v["metric"] == field
            )
            lo, est, hi = [float(r[k]) for k in ("lower95", "delta", "upper95")]
            c = VIOLET if row["method"] == "H" else GREEN
            ax.hlines(y, lo, hi, color=c, lw=1.8)
            ax.vlines([lo, hi], y - 0.095, y + 0.095, color=c, lw=1.3)
            ax.scatter(
                est, y, color=c, marker="s" if c == GREEN else "D", s=43, zorder=3
            )
        ax.set_yticks(range(8), [r["method"] + r["bits"] for r in order])
        ax.set_ylim(7.55, -0.55)
        ax.set_title(title, pad=11, weight="bold")
        ax.axvline(0, lw=1.15, ls="--", color=INK)
        ax.set_xlabel("AP change (points)", labelpad=8)
        ax.grid(axis="x", color="#e0e7eb")
        ax.set_axisbelow(True)
    fig.text(
        0.5,
        0.042,
        "95% paired percentile intervals     ·     2,000 draws of 232 source groups     ·     No multiple-comparison adjustment",
        ha="center",
        color=BASE,
        fontsize=10,
    )
    return fig


def index(rows):
    lookup = {(r["method"], int(r["bits"]), r["calibration"]): r for r in rows}
    assert len(lookup) == len(rows) == 16
    return lookup


def figures(preview=False):
    folder = PREVIEW if preview else DEST / "figures"
    folder.mkdir(exist_ok=True)
    items = index(rows(PREVIEW / "dev.csv" if preview else DEST / "results.csv"))
    pages = {"original": ap_panel(items)}
    if not preview:
        pages.update(
            mirror=ap_panel(items, True),
            person=person(items),
            intervals=intervals(items, rows(DEST / "audit/intervals.csv")),
        )
    with PdfPages(
        (folder if preview else DEST) / "ap.pdf", metadata={"CreationDate": None}
    ) as pdf:
        for name, fig in pages.items():
            fig.savefig(folder / f"{name}.png", dpi=105 if preview else 175)
            if not preview:
                fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    figures(sys.argv[1:] == ["preview"])
