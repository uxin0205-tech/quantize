"""Matplotlib figures. Each point is a mean, paired measurements live in the tables."""

import argparse
import math

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from publication import METHOD, METRIC, SCOPE, Y_SHORT, View, read, setting

INK = "#163343"
TEXT = "#4c6272"
GRID = "#dbe3e9"
LIGHT = "#f1f6f9"
COLORS = ("#1663b2", "#008563", "#d46705")
MARKERS = ("o", "s", "^")
METHOD_STYLE = dict(zip(METHOD, zip(COLORS, MARKERS, strict=True), strict=True))
SCOPE_LABEL = {
    "b": "Backbone\nN5",
    "s": "SS2D\nN6",
    "t": "Transformer\nH5",
    "r": "Readout\nN7",
    "bst": "First three\nN5 / N6 / H5",
    "bstr": "All four\nN5 / N6 / H5 / N7",
}
REFERENCE = "#636c78"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9dafbc",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.major.pad": 8,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "m04-qat",
        "savefig.facecolor": "white",
    }
)


def legend(fig, handles, y=0.91):
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        fontsize=10.5,
        borderaxespad=0,
        columnspacing=2.1,
        handlelength=2.5,
        handletextpad=0.65,
    )


def lines():
    return [
        Line2D(
            [],
            [],
            marker=mk,
            color=c,
            lw=1.7,
            ms=7,
            mec="white",
            mew=0.9,
            label=METHOD[a],
        )
        for a, (c, mk) in METHOD_STYLE.items()
    ]


def partitions(vals):
    """Drop only empty spans. A linear scale is used inside each visible band."""
    v = np.unique(vals)
    delta = np.diff(v)
    span = float(np.ptp(v))
    if len(v) < 2:
        return [(v[0] - 0.01, v[0] + 0.01, 1)]
    # Avoid breaks for minor gaps. No points may be hidden.
    candidates = np.flatnonzero(
        (delta > 0.075) & (delta > span * 0.24) & (delta > np.median(delta) * 5)
    )
    if len(candidates) > 2:
        candidates = candidates[np.argsort(-delta[candidates])[:2]]
    raw = np.split(v, sorted(candidates + 1))
    ranges = np.array([np.ptp(g) for g in raw])
    mass = np.sqrt(ranges / ranges.max()) if ranges.max() > 0 else np.ones(len(ranges))
    mass = np.maximum(mass, 0.27)
    result = []
    for i, g in enumerate(raw):
        gap = min(
            [math.inf]
            + ([g.min() - raw[i - 1].max()] if i else [])
            + ([raw[i + 1].min() - g.max()] if i + 1 < len(raw) else [])
        )
        margin = min(
            gap * 0.18,
            max(np.ptp(g) * 0.115, span * 0.009, 0.01 if len(g) == 1 else 0.0018),
        )
        result.append(
            (float(g.min() - margin), float(g.max() + margin), float(mass[i]))
        )
    assert all(sum(lo < z < hi for lo, hi, _ in result) == 1 for z in vals)
    return result[::-1]


def tick_values(lo, hi, goal):
    chooser = MaxNLocator(nbins=goal, steps=[1, 2, 2.5, 5, 10], min_n_ticks=2)
    ticks = chooser.tick_values(lo, hi)
    ticks = ticks[(ticks > lo + (hi - lo) * 0.025) & (ticks < hi - (hi - lo) * 0.025)]
    if len(ticks) == 0:
        ticks = np.array([(lo + hi) * 0.5])
    digits = next(
        (n for n in range(2, 6) if np.all(np.abs(ticks - np.round(ticks, n)) < 1e-7)), 5
    )
    return ticks, [f"{z:.{digits}f}" for z in ticks]


def metric_plot(v, metric):
    values = {
        a: np.array([v.by["PTQ", s + a][metric] for s in v.scopes]) for a in METHOD
    }
    ref = v.ref[metric]
    ranges = partitions(np.r_[ref, *values.values()])
    h = [z for _, _, z in ranges]
    fig, axes = plt.subplots(
        len(ranges),
        1,
        sharex=True,
        figsize=(10.15, 5.7),
        gridspec_kw={"height_ratios": h, "hspace": 0.062},
        squeeze=False,
    )
    fig.subplots_adjust(left=0.104, right=0.975, top=0.824, bottom=0.165)
    fig.suptitle(METRIC[metric], y=0.966, fontsize=16, fontweight="bold")
    legend(
        fig,
        [
            *lines(),
            Line2D([], [], ls=(0, (5, 3)), lw=1.5, color=REFERENCE, label="PTQ"),
        ],
        0.903,
    )
    x = np.arange(len(v.scopes))
    for i, (ax, (lo, hi, weight)) in enumerate(zip(axes[:, 0], ranges, strict=True)):
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.35, len(x) - 0.65)
        ticks, labs = tick_values(lo, hi, max(2, round(weight / sum(h) * 11)))
        ax.set_yticks(ticks, labs)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="y", which="minor", length=2, color="#acbdc9")
        ax.grid(axis="y", lw=0.75, color=GRID)
        ax.grid(axis="x", lw=0.55, color="#e9eef2")
        if lo <= ref <= hi:
            ax.axhline(ref, color=REFERENCE, ls=(0, (5, 3)), lw=1.55, zorder=2)
        if i + 1 < len(ranges):
            ax.spines["bottom"].set_visible(False)
            ax.plot(
                [0],
                [0],
                transform=ax.transAxes,
                marker=[(-1, -0.58), (1, 0.58)],
                ms=11,
                mew=1.25,
                ls="none",
                color=TEXT,
                clip_on=False,
                zorder=10,
            )
        if i:
            ax.plot(
                [0],
                [1],
                transform=ax.transAxes,
                marker=[(-1, -0.58), (1, 0.58)],
                ms=11,
                mew=1.25,
                ls="none",
                color=TEXT,
                clip_on=False,
                zorder=10,
            )
    # Map each measured point once, then draw the connections in visible space.
    # Independent clipping at different scales disconnects the line at a break.
    top = axes[0, 0].get_position()
    bottom = axes[-1, 0].get_position()
    area = fig.add_axes(
        [top.x0, bottom.y0, top.width, top.y1 - bottom.y0], frameon=False
    )
    area.set_axis_off()
    area.set_xlim(axes[0, 0].get_xlim())
    area.set_ylim(bottom.y0, top.y1)
    spans = [(ax.get_position(), *ax.get_ylim()) for ax in axes[:, 0]]
    for a, (color, marker) in METHOD_STYLE.items():
        y = [
            next(
                p.y0 + p.height * (v - low) / (high - low)
                for p, low, high in spans
                if low < v < high
            )
            for v in values[a]
        ]
        area.plot(
            x,
            y,
            color=color,
            marker=marker,
            lw=1.85,
            ms=8 if marker == "^" else 7.3,
            mec="white",
            mew=1,
            solid_capstyle="round",
            zorder=3,
        )
    for i in range(len(spans) - 1):
        area.axhspan(
            spans[i + 1][0].y1, spans[i][0].y0, facecolor="white", lw=0, zorder=4
        )
    axes[-1, 0].set_xticks(x, [SCOPE_LABEL[s] for s in v.scopes], fontsize=10)
    axes[-1, 0].tick_params(axis="x", pad=9)
    fig.text(
        0.016, 0.494, METRIC[metric], rotation=90, va="center", ha="center", fontsize=11
    )
    fig.text(
        0.54,
        0.029,
        "MambaPose regions updated during QAT",
        ha="center",
        fontsize=10.5,
        color=TEXT,
    )
    return fig


def compare(v, ci=False):
    rows = v.pose[1:] if ci else v.pose
    n = len(rows)
    fig, ax = plt.subplots(figsize=(10.3, max(4.1, n * 0.333 + 1.85)))
    fig.subplots_adjust(
        left=0.301, right=0.96, top=0.85, bottom=max(0.11, 0.62 / fig.get_figheight())
    )
    y = np.arange(n)[::-1]
    ax.set_yticks(
        y,
        [
            setting(r, en=True).replace(" ", "  ·  ", 1)
            if r["scope"] not in ("First three", "All four")
            else r["scope"] + "  ·  " + r["method"]
            for r in rows
        ],
        fontsize=9.7,
    )
    ax.set_ylim(-0.65, n - 0.35)
    for i, r in enumerate(rows):
        if r["scope"] in ["Backbone", "Transformer", "First three"]:
            ax.axhspan(y[i] - 0.5, y[i] + 0.5, color=LIGHT, lw=0, zorder=-4)
    ax.grid(axis="x", color=GRID, lw=0.75)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", pad=8)
    ax.xaxis.set_major_locator(MaxNLocator(8))
    if ci:
        fig.suptitle(
            "Pose AP change",
            fontsize=16,
            y=0.969,
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.893,
            "Paired 95% intervals from 10,000 image resamples  ·  Mean of three seeds",
            color=TEXT,
            fontsize=10,
            ha="center",
        )
        ax.axvline(0, ls="--", color=REFERENCE, lw=1.3)
        for level, r in zip(y, rows, strict=True):
            c, marker = METHOD_STYLE[r["group"][-1]]
            ax.plot(
                [r["delta_low"], r["delta_high"]],
                [level] * 2,
                lw=2.1,
                color=c,
                alpha=0.73,
            )
            ax.scatter(
                r["delta"],
                level,
                marker=marker,
                s=50,
                c=c,
                edgecolors="white",
                linewidths=0.85,
                zorder=4,
            )
        ax.set_xlabel("Pose AP difference from PTQ (points)", labelpad=9, fontsize=11)
    else:
        fig.suptitle(
            "Pose AP by detector and MambaPose training method",
            fontsize=15.5,
            y=0.969,
            fontweight="bold",
        )
        ax.axvline(v.ref["AP"], ls="--", color=REFERENCE, lw=1.1)
        for detector, c, mk, offset in zip(
            Y_SHORT, COLORS, MARKERS, (0.18, 0, -0.18), strict=True
        ):
            ax.scatter(
                [v.by[detector, r["group"]]["AP"] for r in rows],
                y + offset,
                marker=mk,
                s=56,
                c=c,
                edgecolors="white",
                linewidths=0.8,
                label=Y_SHORT[detector],
                zorder=4,
            )
        legend(fig, ax.get_legend_handles_labels()[0], 0.916)
        ax.set_xlabel("Mean Pose AP on COCO val2017", labelpad=9, fontsize=11)
    return fig


def training(v):
    rows = read(v.out / "audit/epochs.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.18), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.092, right=0.984, top=0.77, bottom=0.128, wspace=0.1, hspace=0.33
    )
    fig.suptitle(
        "Vector error during QAT (W8 teacher)", fontsize=16, y=0.969, fontweight="bold"
    )
    legend(fig, lines(), 0.9)
    for i, ax in enumerate(axes.flat):
        if i >= len(v.scopes):
            ax.set_visible(False)
            continue
        scope = v.scopes[i]
        ax.grid(color=GRID, lw=0.66)
        ax.set_title(SCOPE[scope], fontsize=11, pad=8)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.tick_params(axis="x", pad=6)
        for a, (c, mk) in METHOD_STYLE.items():
            values = np.array(
                [
                    [
                        r["vector_nmse"]
                        for r in rows
                        if r["group"] == scope + a and r["epoch"] == epoch
                    ]
                    for epoch in range(9)
                ]
            )
            assert values.shape == (9, 3) and (values > 0).all()
            ax.plot(
                range(9),
                100 * (values / values[0]).mean(1),
                lw=1.45,
                ms=4,
                marker=mk,
                color=c,
                mec="white",
                mew=0.5,
            )
    fig.text(0.5, 0.034, "Epoch", ha="center", fontsize=11)
    fig.text(
        0.019,
        0.456,
        "Vector NMSE (% of initial value)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10.5,
    )
    return fig


def export(v):
    out = v.out / "figures"
    out.mkdir(exist_ok=True)
    with PdfPages(
        v.out / "figures.pdf",
        metadata={"Title": "MambaPose QAT", "CreationDate": None},
    ) as pdf:

        def save(fig, key):
            fig.savefig(out / (key + ".png"), dpi=165)
            fig.savefig(out / (key + ".svg"), metadata={"Date": None})
            pdf.savefig(fig)
            plt.close(fig)

        for metric in METRIC:
            save(metric_plot(v, metric), "pose_" + metric.lower())
        save(compare(v), "combined")
        save(compare(v, True), "paired")
        save(training(v), "training")
    print("6 charts", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview", action="store_true")
    export(View(cli.parse_args().preview))
