"""Matplotlib line figures. Exact values belong in the separate numerical tables."""

from math import ceil, floor

import act_plan as p
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

OUT = p.OUT / "figures"
BLUE = "#1663b2"
GREEN = "#008563"
ORANGE = "#d56a00"
PURPLE = "#7853a9"
RED = "#ae3756"
GRAY = "#657582"
COLORS = [BLUE, GREEN, ORANGE, PURPLE, RED]
MARKS = ["o", "s", "^", "D", "X"]
STYLES = {
    "input": ("Matrix only", GREEN, "s"),
    "uniform": ("Base scales", GRAY, "x"),
    "scaled": ("3 scales", ORANGE, "^"),
    "protected": ("4 at A8", PURPLE, "D"),
    "grouped": ("Local groups", RED, "P"),
    "compact": ("INT16 ×1/×32", BLUE, "o"),
}
DETECT = {
    "person_ap": ("Person AP (COCO val2017)", "person_AP"),
    "ball_ap": ("Ball AP (BBAT validation)", "bbat_ball_AP"),
    "bat_ap": ("Bat AP (BBAT validation)", "bbat_bat_AP"),
    "mlb_ball_ap": ("Ball AP (MLB test)", "mlb_ball_AP"),
    "coco_ball_ap": ("Sports Ball AP (COCO val2017)", "ball_AP"),
    "coco_bat_ap": ("Baseball Bat AP (COCO val2017)", "bat_AP"),
    "bat_endpoints": ("Bat endpoint accuracy (BBAT validation)", "bbat_endpoints"),
}
# Each tuple defines an interval, its major tick increment and relative height.
RANGES = {
    "pose_ap": [
        (40.95, 43.02, 0.8, 17),
        (62.62, 63.48, 0.4, 16),
        (67.16, 68.40, 0.3, 22),
        (69.24, 70.94, 0.25, 45),
    ],
    "pose_ap50": [
        (70.84, 73.65, 1, 23),
        (82.84, 86.05, 0.75, 29),
        (87.54, 88.81, 0.2, 48),
    ],
    "pose_ap75": [
        (43.65, 45.1, 0.6, 18),
        (70.8, 71.35, 0.2, 16),
        (74.69, 76.85, 0.5, 25),
        (77.48, 78.92, 0.25, 41),
    ],
    "arms": [
        (56.03, 57.50, 0.4, 24),
        (76.94, 78.62, 0.4, 29),
        (80.10, 83.50, 0.5, 47),
    ],
    "pose_policies": [
        (-1.13, 7.39, 3, 19),
        (28.82, 33.5, 3, 11),
        (39.9, 42.6, 2, 9),
        (51.16, 63.5, 3, 24),
        (65.34, 71.08, 0.75, 46),
    ],
    "step_range": [
        (-0.08, 0.18, 0.15, 11),
        (41.20, 41.46, 0.1, 19),
        (55.89, 56.28, 0.2, 13),
        (62.66, 62.96, 0.1, 18),
        (67.85, 68.19, 0.15, 16),
        (69.45, 70.5, 0.3, 23),
    ],
    "group_costs": [
        (-0.02, 0.06, 0.05, 11),
        (55.28, 62.55, 1.5, 30),
        (67.74, 69.26, 0.5, 20),
        (69.42, 71.01, 0.25, 39),
    ],
    "person_ap": [
        (47.16, 48.13, 0.5, 22),
        (55.59, 55.94, 0.1, 23),
        (57.20, 57.81, 0.1, 55),
    ],
    "ball_ap": [(45.43, 46.12, 0.25, 23), (50.29, 52.01, 0.2, 77)],
    "bat_ap": [(64.55, 65.12, 0.2, 23), (69.22, 71.44, 0.25, 77)],
    "mlb_ball_ap": [(15.87, 16.48, 0.2, 24), (19.99, 21.29, 0.15, 76)],
    "coco_bat_ap": [(10.18, 10.76, 0.2, 22), (15.61, 18.29, 0.25, 78)],
    "bat_endpoints": [(75.91, 77.55, 0.5, 26), (85.76, 86.91, 0.15, 74)],
}


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#596978",
            "axes.labelcolor": "#293a49",
            "text.color": "#162c3e",
            "xtick.color": "#344556",
            "ytick.color": "#344556",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "fixed-activations",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def axis(ax, key, data):
    ranges = RANGES.get(key)
    lo, hi = np.min(data), np.max(data)
    if not ranges:
        pad = max((hi - lo) * 0.10, 0.06)
        ax.set_ylim(max(0, lo - pad), hi + pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 1.5, 2, 2.5, 5, 10]))
        return
    for v in np.ravel(data):
        assert any(start < v < end for start, end, _, _ in ranges), (key, v)
    gap = 0.047
    n = len(ranges)
    available = 1 - (n - 1) * gap
    where = 0
    edges = []
    heights = []
    major = []
    minor = []
    digits = 1
    for start, end, step, size in ranges:
        edges.extend((start, end))
        top = where + available * size / sum(z[3] for z in ranges)
        heights.extend((where, top))
        labels = np.arange(ceil(start / step), floor(end / step) + 1) * step
        major.extend(labels)
        if abs(round(step, 1) - step) > 1e-6:
            digits = 2
        minor.extend(
            np.arange(ceil(start * 2 / step), floor(end * 2 / step) + 1) * step / 2
        )
        ax.plot(
            [0, 0],
            [where, top],
            lw=0.9,
            color="#526777",
            transform=ax.transAxes,
            clip_on=False,
        )
        if top < 0.9999:
            for y in (top + gap * 0.32, top + gap * 0.66):
                ax.plot(
                    [-0.008, 0.008],
                    [y - 0.006, y + 0.006],
                    lw=1.2,
                    color="#42596b",
                    transform=ax.transAxes,
                    clip_on=False,
                )
        where = top + gap
    assert np.all(np.diff(edges) > 0) and abs(heights[-1] - 1) < 1e-7
    ax.spines["left"].set_visible(False)
    ax.set_yscale(
        "function",
        functions=(
            lambda z: np.interp(z, edges, heights),
            lambda z: np.interp(z, heights, edges),
        ),
    )
    ax.set_ylim(edges[0], edges[-1])
    ax.set_yticks(major, [f"{z:.{digits}f}" for z in major])
    ax.set_yticks(minor, minor=True)
    ax.tick_params(axis="y", which="minor", length=2.3, color="#83909b")


def lineplot(
    key, title, series, ylabel="AP", xlab="Activation precision", reference=None
):
    fig, ax = plt.subplots(figsize=(9, 5.72))
    fig.subplots_adjust(left=0.112, right=0.965, top=0.803, bottom=0.145)
    fig.suptitle(title, y=0.965, fontsize=16.5, fontweight="semibold")
    values = [line[3] for line in series]
    if reference is not None:
        values.append([reference] * 5)
    axis(ax, key, values)
    ax.set_xlim(8.17, 3.83)
    ax.set_xticks(p.BITS, [f"{b}b" for b in p.BITS])
    ax.set_xlabel(xlab, labelpad=9)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", color="#dce4ea", linewidth=0.74)
    ax.grid(axis="x", color="#e8edf1", linewidth=0.61)
    for i, (name, color, marker, vals) in enumerate(series):
        ax.plot(
            p.BITS,
            vals,
            label=name,
            color=color,
            marker=marker,
            lw=1.95 if i == 0 else 1.7,
            ms=6.45 if i == 0 else 5.9,
            mec="white" if marker != "x" else color,
            mew=0.8 if marker != "x" else 1.4,
            zorder=10 - i,
        )
    if reference is not None:
        ax.axhline(
            reference, ls="--", lw=1.45, color=GRAY, label="Original A8", zorder=2
        )
    leg = fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.52, 0.919),
        ncols=len(series) + int(reference is not None),
        columnspacing=1.0 if len(series) > 5 else 1.35,
        handlelength=2.2,
        handletextpad=0.53,
        frameon=False,
        fontsize=9.7 if len(series) > 5 else 10.1,
    )
    fig.canvas.draw()
    assert leg.get_window_extent().width < fig.bbox.width
    return fig


def plots():
    info = p.read(p.OUT / "experiment.json")
    all_rows = p.rows(p.OUT / "tables/equal_width.csv")
    runs = {
        (r["detector"], r["pose"]): r for r in p.rows(p.OUT / "tables/all_pairs.csv")
    }
    main = info["primary"]
    rows = info["results"]
    for k in ("AP", "AP50", "AP75"):
        key = "pose_" + k.lower()
        labels = ("Both models", "YOLO only", "MambaPose only")
        vals = [
            [
                float(
                    runs[
                        (
                            r["detector"] if j != 2 else rows[0]["detector"],
                            r["pose"] if j != 1 else rows[0]["pose"],
                        )
                    ][k]
                )
                for r in rows
            ]
            for j in range(3)
        ]
        curve = [(labels[i], COLORS[i], MARKS[i], v) for i, v in enumerate(vals)]
        yield (
            key,
            lineplot(
                key,
                f"Pose {k} (fixed PTQ weights)",
                curve,
                k,
                reference=float(runs[("input8", "input8")][k]),
            ),
        )
    k = "pose_policies"
    methods = [main] + [m for m in info["policies"] if m != main]
    curves = [
        (*STYLES[m], [float(r["AP"]) for r in all_rows if r["scope"] == m])
        for m in methods
    ]
    yield k, lineplot(k, "Pose AP (activation settings)", curves)
    k = "step_range"
    trial = p.rows(p.OUT / "tables/range_check.csv")
    curves = [
        (label, COLORS[i], MARKS[i], [float(r[field]) for r in trial])
        for i, (field, label) in enumerate(
            [
                ("compact_AP", "INT16 (×1 or ×32)"),
                ("literal_AP", "Standard INT16"),
                ("range_AP", "Extended INT32"),
            ]
        )
    ]
    yield k, lineplot(k, "Pose AP (MambaPose scale range)", curves)
    k = "group_costs"
    costs = p.rows(p.OUT / "tables/group_costs.csv")
    curves = []
    for i, limit in enumerate((16, 8, 4, 2)):
        items = [r for r in costs if int(r["max_group"]) == limit]
        assert [int(r["bits"]) for r in items] == list(p.BITS)
        curves.append(
            (
                f"Max. {limit} channels",
                COLORS[i],
                MARKS[i],
                [float(r["AP"]) for r in items],
            )
        )
    yield k, lineplot(k, "Pose AP (MambaPose channel groups)", curves)
    k = "arms"
    curves = [
        (name, COLORS[i], MARKS[i], [r[field] for r in rows])
        for i, (name, field) in enumerate(
            [("Wrists and elbows", "arms"), ("Wrists", "wrists"), ("Elbows", "elbows")]
        )
    ]
    yield k, lineplot(k, "Arm keypoint accuracy (fixed PTQ weights)", curves, "PCK (%)")
    dr = p.rows(p.OUT / "tables/detectors.csv")
    for k, (title, metric) in DETECT.items():
        curves = [
            (
                name,
                COLORS[i],
                MARKS[i],
                [float(r[metric]) for r in dr if r["detector"].startswith(scope)],
            )
            for i, (scope, name) in enumerate(
                [("uniform", "All feature boundaries"), ("input", "Matrix inputs only")]
            )
        ]
        yield (
            k,
            lineplot(
                k,
                title,
                curves,
                "AP" if metric != "bbat_endpoints" else "Endpoint accuracy (%)",
                "YOLO activation precision",
            ),
        )


def main():
    style()
    OUT.mkdir(exist_ok=True)
    with PdfPages(
        p.OUT / "figures.pdf",
        metadata={"Title": "Activation precision | YOLO and MambaPose"},
    ) as pdf:
        for key, fig in plots():
            fig.savefig(OUT / (key + ".png"), dpi=200)
            fig.savefig(OUT / (key + ".svg"), metadata={"Date": None})
            pdf.savefig(fig)
            plt.close(fig)
            print("Saved", key)


if __name__ == "__main__":
    main()
