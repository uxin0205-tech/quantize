"""Make the Backbone figures and the standalone AP table from the verified CSV."""

import base64
import csv
import json
from math import ceil, floor
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collect import AP, BITS, DEST, METHODS, TERNARY
from matplotlib.backends.backend_pdf import PdfPages

OUT = DEST / "figures"
# Compact, white-edged markers distinguish the closest 6b points.
STYLE = {
    "N": {"color": "#1663b2", "marker": "o", "ms": 5.5, "zorder": 4},
    "C": {
        "color": "#008563",
        "marker": "s",
        "ms": 5.15,
        "zorder": 5,
    },
    "LSQ": {"color": "#da7000", "marker": "^", "ms": 6.25},
    "W": {"color": "#b43a55", "marker": "X", "ms": 6.15},
    TERNARY: {"color": "#7552a8", "marker": "*", "ms": 13, "ls": "none"},
}


def load():
    with (DEST / "results.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    values = {(r["method"], int(r["bits"])): {k: float(r[k]) for k in AP} for r in rows}
    expected = {(m, b) for m in METHODS for b in BITS} | {(TERNARY, 3)}
    assert len(rows) == len(expected) and values.keys() == expected
    proof = json.loads((DEST / "provenance.json").read_text())
    original = {r["run"]: r for r in proof["results"]}
    for row in rows:
        assert all(original[row["run"]][k] == float(row[k]) for k in AP)
    return values, proof["ternary_selection"]["selected"]


# Each range is linear within the indicated limits, with its own major tick step.
# From low to high: the low pair at 4b, the remaining lower scores, and all 6b/7b points.
RANGES = {
    "person_AP": ((50.28, 51.22, 0.5), (56.65, 59.48, 0.5), (59.85, 60.74, 0.1)),
    "ball_AP": ((54.32, 55.69, 0.5), (61.48, 67.62, 1), (67.86, 68.94, 0.1)),
    "bat_AP": ((70.08, 71.18, 0.5), (76.69, 78.08, 0.5), (79.05, 80.37, 0.1)),
}


def ticks(lo, hi, step):
    return np.arange(ceil(lo / step), floor(hi / step) + 1) * step


def set_ap_axis(ax, values, key):
    tri = values[TERNARY, 3][key]
    center = floor(tri * 2) / 2 + 0.25
    ranges = [(center - 0.60, center + 0.60, 0.5), *RANGES[key]]
    for (m, b), row in values.items():
        y = row[key]
        if not any(lo < y < hi for lo, hi, _ in ranges):
            raise ValueError(f"{m} {b}b {key} falls in a break or outside the plot")
        if b in (6, 7) and y <= ranges[-1][0]:
            raise ValueError(f"{m} {b}b {key} lies outside the fine scale")

    # Rescale the axis only. All lines and markers retain their actual AP values.
    limits = [bound for lo, hi, _ in ranges for bound in (lo, hi)]
    if np.any(np.diff(limits) <= 0):
        raise ValueError(f"{key} requires disjoint AP ranges in increasing order")
    # Each pair defines a visible band in axes coordinates. The fine band uses
    # just over half the height to separate differences of about 0.02 AP.
    heights = [0, 0.07, 0.091, 0.195, 0.216, 0.425, 0.446, 1]
    ax.set_yscale(
        "function",
        functions=(
            lambda y: np.interp(y, limits, heights),
            lambda h: np.interp(h, heights, limits),
        ),
    )
    ax.set_ylim(limits[0], limits[-1])
    major = np.concatenate([ticks(*band) for band in ranges])
    minor = np.concatenate(
        [ticks(lo, hi, step / 2) for lo, hi, step in ranges[1:-1]]
        + [ticks(*ranges[-1][:2], 0.02)]
    )
    ax.set_yticks(major, [f"{y:.1f}" for y in major])
    ax.set_yticks(minor, minor=True)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="y", which="minor", length=2.5, color="#8996a3")
    ax.spines["left"].set_visible(False)
    # Only the spine breaks. The curves run continuously across the scale changes.
    for i in range(0, len(heights), 2):
        ax.plot(
            [0, 0],
            heights[i : i + 2],
            transform=ax.transAxes,
            clip_on=False,
            color="#263442",
            lw=0.85,
        )
        if i == 0:
            continue
        mid = (heights[i - 1] + heights[i]) / 2
        ax.plot(
            [0, 0],
            [mid - 0.006, mid + 0.006],
            transform=ax.transAxes,
            clip_on=False,
            color="#263442",
            marker=[(-1, -0.43), (1, 0.43)],
            ms=10,
            mew=1.35,
            ls="none",
            zorder=9,
        )


def plot_metric(values, variant, key):
    fig, ax = plt.subplots(figsize=(9, 8.35))
    fig.subplots_adjust(left=0.118, right=0.974, bottom=0.095, top=0.875)
    fig.suptitle(key.split("_")[0].title() + " AP", y=0.98, fontsize=18, weight="bold")
    ax.set_ylabel("AP (IoU 0.50–0.95)", labelpad=9)
    set_ap_axis(ax, values, key)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5dce3", lw=0.75, linestyle="--")
    ax.grid(axis="x", color="#e0e6ec", lw=0.7, linestyle=":")
    ax.tick_params(direction="out", pad=5, length=4)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#263442")
    bits = (*BITS, 3)
    ax.set_xlim(bits[0] + 0.18, bits[-1] - 0.18)
    ax.set_xticks(bits, [f"{b}b" for b in bits])
    ax.set_xlabel("Backbone weight precision", labelpad=9)
    for method in METHODS:
        ax.plot(
            BITS,
            [values[method, b][key] for b in BITS],
            label=method,
            ls="-",
            linewidth=1.7,
            mec="white",
            mew=0.7,
            **STYLE[method],
        )
    ax.plot(3, values[TERNARY, 3][key], label=variant + " (ternary)", **STYLE[TERNARY])
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncols=len(METHODS) + 1,
        columnspacing=1.7,
        handlelength=2.5,
        handletextpad=0.55,
        frameon=False,
    )
    return fig


def make_table(values, variant):
    fig, ax = plt.subplots(figsize=(8.5, 10.4))
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.09, top=0.888)
    ax.axis("off")
    fig.text(0.055, 0.948, "Backbone AP", fontsize=20, weight="bold")
    fig.text(
        0.055,
        0.91,
        "YOLO S16    /    Bounding box AP (IoU 0.50–0.95)    /    Original images",
        fontsize=11,
        color="#435160",
    )
    keys = [(m, b) for b in BITS for m in METHODS] + [(TERNARY, 3)]
    rows = []
    for m, b in keys:
        rows.append(
            [
                f"{b}b",
                variant + " (ternary)" if m == TERNARY else m,
                *(f"{values[m, b][k]:.3f}" for k in AP),
            ]
        )
    tbl = ax.table(
        cellText=rows,
        colLabels=["Bits", "Method", "Person AP", "Ball AP", "Bat AP"],
        colWidths=[0.12, 0.265, 0.225, 0.195, 0.195],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(0)
        if r == 0:
            cell.set_facecolor("#223b51")
            cell.set_text_props(color="white", weight="bold")
            continue
        m, b = keys[r - 1]
        cell.set_facecolor("#f0f4f8" if b % 2 == 1 else "white")
        if c == 1:
            cell.set_text_props(color=STYLE[m]["color"], weight="bold")
        if c >= 2 and b in BITS:
            key = AP[c - 2]
            if values[m, b][key] == max(values[other, b][key] for other in METHODS):
                cell.set_text_props(weight="bold")
                cell.set_facecolor("#dbefeb")
    fig.text(
        0.055,
        0.052,
        "Bold cells mark the highest AP at each precision from 7b to 4b.",
        fontsize=10.5,
    )
    fig.text(
        0.055,
        0.028,
        "Only the selected ternary method was included at 3b.",
        fontsize=10.5,
    )
    return fig


def save_figures(values, variant):
    OUT.mkdir(parents=True, exist_ok=True)
    with PdfPages(
        DEST / "backbone_ap.pdf",
        metadata={"Title": "YOLO S16 Backbone AP", "CreationDate": None},
    ) as pdf:
        for key in AP:
            fig = plot_metric(values, variant, key)
            stem = OUT / key.lower()
            fig.savefig(stem.with_suffix(".png"), dpi=260)
            fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
            pdf.savefig(fig)
            plt.close(fig)


def gallery():
    # All graphics are pre-rendered with Matplotlib. The page only switches images.
    template = Path(__file__).with_name("viewer.html.in").read_text()
    for key in AP:
        data = (OUT / (key.lower() + ".svg")).read_bytes()
        template = template.replace(
            f"@@{key}@@", base64.b64encode(data).decode("ascii")
        )
    table = base64.b64encode((DEST / "ap_table.png").read_bytes()).decode("ascii")
    template = template.replace("@@table@@", table)
    assert "@@" not in template
    (DEST / "index.html").write_text(template)


def main():
    values, variant = load()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.labelcolor": "#192430",
            "text.color": "#192430",
            "xtick.color": "#263442",
            "ytick.color": "#263442",
            "svg.hashsalt": "backbone-ap",
            "pdf.fonttype": 42,
        }
    )
    save_figures(values, variant)
    table = make_table(values, variant)
    table.savefig(
        DEST / "ap_table.pdf",
        metadata={"CreationDate": None, "Title": "Backbone AP table"},
    )
    table.savefig(DEST / "ap_table.png", dpi=210)
    plt.close(table)
    gallery()


if __name__ == "__main__":
    main()
