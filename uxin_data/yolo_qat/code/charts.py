"""Build publication plots with Python and Matplotlib from the local CSVs only."""

import csv
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator

DEST = Path(__file__).resolve().parents[1]
FIGS = DEST / "figures"
AUDIT = DEST / "audit"
INK = "#20354a"
SUB = "#546b7b"
GRID = "#d2dce2"
STYLES = {"C6": ("#008563", "s", "-")}
LABELS = {
    "person_AP": "COCO Person",
    "pose_AP": "COCO Pose",
    "ball_AP": "BBAT Ball",
    "bat_AP": "BBAT Bat",
}
DEV_LABELS = {"ball_AP": "Ball", "bat_AP": "Bat"}
PHASES = ("inherited", "PTQ", "reduced")

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": SUB,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.formatter.useoffset": False,
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.hashsalt": "yolo-qat-c6-h5-c7-h6",
    }
)


def rows(file):
    with file.open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def top(fig, title, subtitle):
    fig.suptitle(
        f"{title} (fixed Backbone C6, Person Head C7, Ball & Bat Head H6)",
        y=0.966,
        fontsize=14.6,
        color="black",
        weight="bold",
    )
    fig.text(0.5, 0.873, subtitle, fontsize=10.4, va="center", ha="center", color=SUB)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=GRID, linewidth=0.75, ls="--")
    if axis == "y":
        ax.grid(True, axis="x", color="#e0e6ec", linewidth=0.7, ls=":")
    ax.tick_params(which="major", length=3.8, labelsize=10, pad=5)
    ax.tick_params(which="minor", length=2.1, color=SUB)
    getattr(ax, axis + "axis").set_minor_locator(AutoMinorLocator(4))


def training():
    data = rows(AUDIT / "epochs.csv")
    assert len(data) == 40 and {r["backbone"] for r in data} == {"C6"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8))
    fig.subplots_adjust(left=0.086, right=0.977, wspace=0.275, bottom=0.178, top=0.747)
    top(
        fig,
        "Neck QAT Holdout NMSE by Epoch",
        "Person-weighted NMSE on 64 images. Lower values indicate closer agreement with the W8 Neck teacher.",
    )
    for ax, key, txt in zip(
        axes,
        ("inherited", "reduced"),
        ("Original learning rates", "Learning rates × 1/20"),
        strict=True,
    ):
        xs = np.arange(5)
        for b, (color, marker, ls) in STYLES.items():
            lines = []
            for s in ("1221", "1222", "1223"):
                series = {
                    int(r["epoch"]): float(r["person_NMSE"])
                    for r in data
                    if r["backbone"] == b and r["role"] == key and r["seed"] == s
                }
                assert set(series) == set(xs)
                lines.append([series[i] for i in xs])
            for v in lines:
                ax.plot(xs, v, lw=1, ls=ls, c=color, alpha=0.21)
            ax.plot(
                xs,
                np.mean(lines, axis=0),
                color=color,
                ls=ls,
                lw=2.3,
                marker=marker,
                ms=6.1,
                mec=color,
                mew=1.7,
                mfc="white",
                zorder=3,
            )
        ax.set_title(txt, pad=13, fontsize=12, weight="bold")
        ax.set_xlim(-0.13, 4.13)
        ax.set_xticks(xs, ["PTQ", "1", "2", "3", "4"])
        ax.set_xlabel("Epoch", labelpad=6)
        ax.set_ylabel("Holdout NMSE", labelpad=8)
        ax.yaxis.set_major_locator(
            MultipleLocator(0.02 if key == "inherited" else 0.0005)
        )
        low, high = ax.get_ylim()
        ax.set_ylim(
            (0, max(0.110, high))
            if key == "inherited"
            else (min(0.011, low), max(0.01425, high))
        )
        grid(ax)
    fig.text(
        0.035,
        0.038,
        "Bold lines show three-seed means. Thin lines show each run. Vertical scales differ between panels.",
        color=SUB,
        fontsize=10,
    )
    return fig


def ap(data, view="formal"):
    """The two QAT variants branch from a shared central PTQ per backbone."""
    assert view in ("formal", "dev")
    assert len(data) == 7 and {r["evaluation"] for r in data} == {"no-flip"}
    assert {r["backbone"] for r in data} == {"C6"}
    formal = view == "formal"
    if formal:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
        fig.subplots_adjust(
            left=0.077, right=0.977, top=0.80, bottom=0.119, wspace=0.23, hspace=0.50
        )
        title = "Neck H5 QAT Validation AP"
        sub = "COCO val2017 (5,000) for Person and Pose   •   BBAT formal-val (683) for Ball and Bat   •   No flip"
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.1))
        fig.subplots_adjust(
            left=0.067, right=0.981, top=0.747, bottom=0.173, wspace=0.37
        )
        title = "Neck H5 QAT Development AP"
        sub = "BBAT search-val   •   600 images   •   No flip"
    top(fig, title, sub)
    labels = (LABELS if formal else DEV_LABELS).items()
    for ax, (key, label) in zip(axes.flat, labels, strict=True):
        f = key if formal else view + "_" + key
        ax.set_title(label + " AP", fontsize=12, weight="bold", pad=10)
        ax.set_ylabel("AP", labelpad=5)
        for b, (color, marker, ls) in STYLES.items():
            series = []
            for x, phase in enumerate(PHASES):
                points = [
                    float(r[f])
                    for r in data
                    if r["backbone"] == b and r["condition"] == phase
                ]
                assert len(points) == (1 if phase == "PTQ" else 3)
                mean = np.mean(points)
                series.append(mean)
                if phase == "PTQ":
                    ax.axhline(mean, color=SUB, ls="--", lw=1, alpha=0.75, zorder=1)
                if phase != "PTQ":
                    outer = x + (0.14 if x == 2 else -0.14)
                    ax.scatter(
                        outer + np.array([-0.044, 0, 0.044]),
                        points,
                        s=19,
                        marker=marker,
                        alpha=0.65,
                        color=color,
                        edgecolors="none",
                        zorder=2,
                    )
                ax.plot(
                    x,
                    mean,
                    marker=marker,
                    ms=6.8,
                    mew=1.7,
                    mec=color,
                    mfc="white" if x == 1 else color,
                    zorder=3,
                )
            ax.plot(np.arange(3), series, ls=ls, c=color, lw=1.95, zorder=1)
        ax.set_xlim(-0.38, 2.38)
        ax.set_xticks([0, 1, 2], ["QAT ×1", "PTQ", "QAT ×1/20"])
        ax.margins(y=0.13)
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=6 if formal else 8, steps=[1, 1.5, 2, 2.5, 4, 5, 8, 10])
        )
        grid(ax)
    fig.text(
        0.035,
        0.041,
        "Dashed lines mark PTQ. Large squares show QAT means. Small squares show seeds 1221, 1222 and 1223 from left to right.",
        color=SUB,
        fontsize=10,
    )
    return fig


def intervals():
    data = rows(AUDIT / "comparisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.186, right=0.969, top=0.747, bottom=0.186, wspace=0.135)
    top(
        fig,
        "Neck H5 QAT AP Change from PTQ",
        "COCO val2017 (5,000) and BBAT formal-val (683)   •   No flip   •   95% paired bootstrap intervals",
    )
    for ax, method in zip(axes, ("inherited", "reduced"), strict=True):
        ax.set_title(
            "Original learning rates"
            if method == "inherited"
            else "Learning rates × 1/20",
            fontsize=12,
            weight="bold",
            pad=13,
        )
        ax.axvline(0, color=SUB, lw=1.15, zorder=2)
        for i, key in enumerate(LABELS):
            for b, (color, marker, ls) in STYLES.items():
                (r,) = [
                    r
                    for r in data
                    if r["condition"] == method
                    and r["backbone"] == b
                    and r["base_condition"] == "PTQ"
                    and r["base_backbone"] == b
                    and r["metric"] == key
                ]
                point, low, high = [float(r[k]) for k in ("delta", "low95", "high95")]
                y = i
                ax.plot([low, high], [y, y], c=color, lw=1.65, ls=ls)
                ax.plot([low, high], [y, y], c=color, marker="|", ls="", ms=7, mew=1.4)
                ax.plot(
                    point,
                    y,
                    color=color,
                    marker=marker,
                    mec=color,
                    mfc="white",
                    mew=1.7,
                    ms=6.4,
                )
        ax.set_yticks(np.arange(len(LABELS)), list(LABELS.values()))
        ax.set_ylim(len(LABELS) - 0.48, -0.52)
        ax.set_xlabel("Change in AP points", labelpad=8)
        ax.margins(x=0.09)
        grid(ax, "x")
    # Fixed half-point ticks inside the common range, including zero.
    left, right = axes[0].get_xlim()
    axes[0].set_xticks(np.arange(np.ceil(2 * left), np.floor(2 * right) + 1) / 2)
    fig.text(
        0.035,
        0.042,
        "COCO resamples images. BBAT resamples source groups. Each interval holds all three trained models fixed.",
        fontsize=10,
        color=SUB,
    )
    return fig


def save(fig, name, pdf=None):
    FIGS.mkdir(exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text() and text.get_alpha() != 0:
            box = text.get_window_extent(renderer)
            if box.width > 0 and box.height > 0:
                assert (
                    box.x0 >= -1
                    and box.y0 >= -1
                    and box.x1 <= fig.bbox.width + 1
                    and box.y1 <= fig.bbox.height + 1
                ), (text.get_text(), box)
    fig.savefig(FIGS / (name + ".png"), dpi=225)
    fig.savefig(FIGS / (name + ".svg"), metadata={"Date": None})
    if pdf is not None:
        pdf.savefig(fig)
    print(name)
    plt.close(fig)


def panel_list():
    data = rows(DEST / "results.csv")
    yield "validation", ap(data)
    yield "intervals", intervals()
    yield "development", ap(data, "dev")
    yield "training", training()


def main():
    if sys.argv[1:] == ["training"]:
        save(training(), "training")
        return
    if sys.argv[1:] == ["dev"]:
        data = rows(DEST.parents[1] / ".work/yolo_qat/preview/results.csv")
        save(ap(data, "dev"), "development")
        return
    assert not sys.argv[1:]
    with PdfPages(
        DEST / "ap.pdf", metadata={"Title": "YOLO Neck QAT", "CreationDate": None}
    ) as pdf:
        for name, fig in panel_list():
            save(fig, name, pdf)


if __name__ == "__main__":
    assert __debug__
    main()
