"""Plot the measured C6 PTQ results without loading a detector or a GPU runtime."""

import base64
import csv
import json
from math import ceil, floor

import matplotlib as mpl
import numpy as np
import plan
from plan import BITS, CODE, METRICS, PROFILE

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# The curves are shared across regions. Tables retain all measured candidates.
SERIES = {
    "N": ("#1663b2", "o", 5.7),
    "P": ("#008563", "s", 6.6),
    "LSQ": ("#da7000", "^", 6.4),
    "H": ("#7545ac", "D", 4.8),
    "W": ("#b43a55", "X", 6.2),
}
OKS = {"AP": "0.50–0.95", "AP50": "0.50", "AP75": "0.75"}
# (bottom, top, major spacing, minor subdivisions, share of chart height)
BANDS = {
    "AP": (
        (67.865, 68.255, 0.2, 4, 0.115),
        (69.774, 70.237, 0.2, 4, 0.13),
        (70.299, 70.510, 0.05, 5, 0.215),
        (70.542, 70.738, 0.02, 4, 0.54),
    ),
    "AP50": (
        (86.663, 86.688, 0.01, 2, 0.11),
        (87.732, 87.795, 0.02, 4, 0.16),
        (87.802, 87.875, 0.01, 5, 0.73),
    ),
    "AP75": (
        (74.385, 77.025, 0.5, 5, 0.237),
        (77.586, 77.815, 0.05, 5, 0.218),
        (77.825, 77.951, 0.01, 5, 0.545),
    ),
}


def load(study):
    proof = json.loads((study.DEST / "provenance.json").read_bytes())
    assert proof["detector"]["profile"] == PROFILE
    assert proof["detector"]["phase"] == "PTQ" and proof["images"] == 5000
    with (study.DEST / "results.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    values = {}
    for r in rows:
        name, b = r["method"], int(r["bits"])
        tag = name.lower() + str(b)
        assert r["run"] == study.key(tag) and r["detector"] == PROFILE
        assert int(r["boxes"]) == proof["crops"]["n"] == 11008
        assert (
            int(r["images"]) == 5000
            and r["run"] == proof["results"][tag]["model"]["key"]
        )
        values[name, b] = {k: float(r[k]) for k in METRICS}
        assert all(values[name, b][k] == proof["results"][tag][k] for k in METRICS)
    assert len(rows) == len(study.CASES) and values.keys() == set(study.CASES.values())
    return values, proof["w8"]


def ticks(low, high, step):
    return np.arange(ceil(low / step), floor(high / step) + 1) * step


def scale(ax, values, metric, bands):
    points = [r[metric] for r in values.values()]
    assert all(any(lo < p < hi for lo, hi, *_ in bands) for p in points)
    bounds = [v for lo, hi, *_ in bands for v in (lo, hi)]
    assert np.all(np.diff(bounds) > 0)
    gap = 0.028
    spans = np.array([b[-1] for b in bands], float)
    spans *= (1 - gap * (len(spans) - 1)) / spans.sum()
    heights = []
    start = 0
    for length in spans:
        heights += [start, start + length]
        start += length + gap
    ax.set_yscale(
        "function",
        functions=(
            lambda v: np.interp(v, bounds, heights),
            lambda h: np.interp(h, heights, bounds),
        ),
    )
    ax.set_ylim(bounds[0], bounds[-1])
    major = np.concatenate([ticks(lo, hi, s) for lo, hi, s, *_ in bands])
    minor = np.concatenate([ticks(lo, hi, s / n) for lo, hi, s, n, _ in bands])
    precision = max(1, max(len(f"{b[2]:.4f}".rstrip("0").split(".")[1]) for b in bands))
    ax.set_yticks(major, [f"{v:.{precision}f}" for v in major])
    ax.set_yticks(minor, minor=True)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="y", which="minor", length=2.5, color="#8996a3")
    ax.spines["left"].set_visible(False)
    for i in range(0, len(heights), 2):
        ax.plot(
            [0, 0],
            heights[i : i + 2],
            transform=ax.transAxes,
            clip_on=False,
            color="#263442",
            lw=0.85,
        )
        if i:
            mid = heights[i] - gap / 2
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


def chart(values, metric, bands, region, suffix):
    fig, ax = plt.subplots(figsize=(9, 8.35))
    fig.subplots_adjust(left=0.125, right=0.974, bottom=0.095, top=0.875)
    fig.suptitle(
        f"Pose {metric}{suffix}",
        y=0.98,
        fontsize=16 if suffix else 18,
        weight="bold",
    )
    ax.set_ylabel(f"AP (OKS {OKS[metric]})", labelpad=9)
    ax.set_xlabel(f"MambaPose {region} weight precision", labelpad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5dce3", lw=0.75, linestyle="--")
    ax.grid(axis="x", color="#e0e6ec", lw=0.7, linestyle=":")
    ax.tick_params(direction="out", pad=5, length=4)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#263442")
    ax.set_xlim(7.14, 3.86)
    ax.set_xticks(BITS, [f"{b}b" for b in BITS])
    scale(ax, values, metric, bands)
    for method, (color, marker, size) in SERIES.items():
        ax.plot(
            BITS,
            [values[method, b][metric] for b in BITS],
            label=method,
            color=color,
            marker=marker,
            ms=size,
            mec="white",
            mew=0.7,
            lw=1.7,
        )
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncols=len(SERIES),
        columnspacing=1.55,
        handlelength=2.35,
        handletextpad=0.55,
        frameon=False,
    )
    return fig


def table(study, values, w8, region, detail, decimals):
    fig, ax = plt.subplots(figsize=(8.5, 11))
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.1, top=0.882)
    ax.axis("off")
    fig.text(0.055, 0.948, f"MambaPose {region} AP", fontsize=20, weight="bold")
    fig.text(
        0.055,
        0.915,
        f"COCO val2017    /    {detail}",
        fontsize=10.5,
        color="#435160",
    )
    rows = []
    for m, b in study.CASES.values():
        v = values[m, b]
        rows.append(
            [
                f"{b}b",
                m,
                *(f"{v[k]:.{decimals}f}" for k in METRICS),
                f"{v['AP'] - w8['AP']:+.{decimals}f}",
            ]
        )
    cells = ax.table(
        cellText=rows,
        colLabels=["Bits", "Method", "Pose AP", "Pose AP50", "Pose AP75", "Δ AP vs W8"],
        colWidths=[0.10, 0.16, 0.17, 0.19, 0.19, 0.19],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    cells.auto_set_font_size(False)
    cells.set_fontsize(11.5)
    for (r, c), cell in cells.get_celld().items():
        cell.set_linewidth(0)
        if r == 0:
            cell.set_facecolor("#223b51")
            cell.set_text_props(color="white", weight="bold", fontsize=10.5)
            continue
        m, b = list(study.CASES.values())[r - 1]
        cell.set_facecolor("#f0f4f8" if b % 2 == 1 else "white")
        if c == 1:
            color = SERIES[m][0] if m in SERIES else "#355166"
            cell.set_text_props(color=color, weight="bold")
        if 2 <= c <= 4:
            k = METRICS[c - 2]
            if values[m, b][k] == max(values[other, b][k] for other in study.METHODS):
                cell.set_text_props(weight="bold")
                cell.set_facecolor("#dbefeb")
    fig.text(
        0.055,
        0.058,
        f"{region} W8     "
        + "     /     ".join(f"{k}  {w8[k]:.{decimals}f}" for k in METRICS),
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.055,
        0.031,
        "Green marks the highest score in each bit group before rounding.",
        fontsize=10.5,
    )
    return fig


def render(study, bands, region, detail, *, fixed="", comparison="", decimals=3):
    values, w8 = load(study)
    plotted = {(m, b): values[m, b] for m in SERIES for b in BITS}
    suffix = f" (fixed {fixed})" if fixed else ""
    dest = study.DEST
    out = dest / "figures"
    out.mkdir(exist_ok=True)
    pdfname = region.lower() + "_ap.pdf"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.labelcolor": "#192430",
            "text.color": "#192430",
            "xtick.color": "#263442",
            "ytick.color": "#263442",
            "svg.hashsalt": "mamba-" + region.lower(),
            "pdf.fonttype": 42,
        }
    )
    page = (CODE / "viewer.html.in").read_text()
    other = {
        "Backbone": "SS2D",
        "SS2D": "Backbone",
        "Transformer": "SS2D",
        "Readout": "Transformer",
    }[region]
    page = page.replace("@@other@@", other).replace("@@otherpath@@", other.lower())
    page = page.replace("@@region@@", region).replace("@@detail@@", detail)
    page = page.replace("@@pdf@@", pdfname).replace("@@suffix@@", suffix)
    page = page.replace("@@methods@@", "、".join(SERIES))
    page = page.replace("@@comparison@@", comparison)
    meta = {"CreationDate": None, "Title": f"MambaPose {region} AP{suffix}"}
    with PdfPages(dest / pdfname, metadata=meta) as pdf:
        for metric in METRICS:
            fig = chart(plotted, metric, bands[metric], region, suffix)
            pdf.savefig(fig)
            dst = out / ("pose_" + metric.lower())
            fig.savefig(dst.with_suffix(".png"), dpi=260)
            svg = dst.with_suffix(".svg")
            fig.savefig(svg, metadata={"Date": None})
            plt.close(fig)
            page = page.replace(
                f"@@{metric}@@", base64.b64encode(svg.read_bytes()).decode()
            )
    fig = table(study, values, w8, region, detail, decimals)
    fig.savefig(dest / "ap_table.pdf", metadata=meta)
    sheet = dest / "ap_table.png"
    fig.savefig(sheet, dpi=210)
    plt.close(fig)
    page = page.replace("@@table@@", base64.b64encode(sheet.read_bytes()).decode())
    (dest / "index.html").write_text(page)


if __name__ == "__main__":
    render(
        plan,
        BANDS,
        "Backbone",
        "SS2D, Transformer and Readout at W8",
    )
