"""English matplotlib figures in the project's backbone style. The values live in separate tables."""

from itertools import pairwise

import act_plan as p
import activation_plots as base
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from width_data import BITS, OUT

# Each band is linear. Omit only intervals containing no observations.
BANDS = {
    "simple_ap": [
        (-0.2, 0.35, 0.5, 8),
        (21, 25, 1.5, 18),
        (67.45, 69.09, 0.5, 22),
        (69.94, 70.58, 0.1, 52),
    ],
    "simple_ap50": [
        (-0.12, 0.25, 0.5, 7),
        (63, 70, 2, 20),
        (83.76, 84.43, 0.3, 12),
        (87.54, 87.91, 0.1, 46),
        (88.54, 88.73, 0.1, 15),
    ],
    "simple_ap75": [
        (-0.11, 0.22, 0.25, 8),
        (7.0, 10.4, 1, 17),
        (74.73, 76.98, 0.5, 27),
        (77.65, 77.92, 0.05, 48),
    ],
    "simple_grid": [
        (-0.2, 0.4, 0.5, 8),
        (21.0, 24.35, 1, 18),
        (65.45, 67.92, 1, 14),
        (68.15, 69.1, 0.25, 18),
        (69.69, 70.56, 0.2, 42),
    ],
    "yolo_delta": [
        (-10.63, -9.95, 0.5, 10),
        (-6.48, -5.71, 0.25, 18),
        (-2.04, 0.15, 0.25, 72),
    ],
    "person_ap": [
        (47.12, 48.11, 0.4, 16),
        (55.52, 56.03, 0.2, 15),
        (57.16, 57.83, 0.1, 69),
    ],
    "ball_ap": [(45.43, 46.13, 0.3, 16), (50.26, 52.04, 0.2, 84)],
    "bat_ap": [(64.55, 65.13, 0.25, 16), (69.19, 71.42, 0.25, 84)],
    "pose_ap": [
        (41.5, 43.93, 1, 14),
        (62.95, 63.74, 0.3, 13),
        (67.49, 69.08, 0.5, 22),
        (69.94, 70.57, 0.1, 51),
    ],
    "pose_ap50": [
        (70.75, 74.49, 1.5, 20),
        (83.83, 86.02, 0.5, 24),
        (87.64, 87.88, 0.05, 42),
        (88.52, 88.73, 0.1, 14),
    ],
    "pose_ap75": [
        (44.18, 47.22, 1, 18),
        (70.98, 72.41, 0.5, 16),
        (74.82, 76.86, 0.5, 24),
        (77.66, 77.89, 0.05, 42),
    ],
    "mamba_ap": [
        (42.27, 44.02, 0.5, 17),
        (63.29, 63.96, 0.25, 12),
        (67.99, 69.09, 0.5, 19),
        (69.41, 70.56, 0.2, 52),
    ],
    "step_ap": [
        (-0.42, 0.55, 1, 7),
        (23.55, 24.39, 1, 7),
        (43.22, 44.2, 1, 7),
        (56.51, 57.52, 1, 7),
        (63.31, 64.11, 1, 7),
        (68.55, 69.10, 0.25, 17),
        (70.23, 70.47, 0.05, 48),
    ],
    "groups": [
        (-0.08, 0.15, 0.2, 9),
        (55.93, 57.44, 0.5, 18),
        (67.97, 69.12, 0.4, 18),
        (69.48, 70.51, 0.15, 55),
    ],
    "crowdpose": [
        (75.58, 76.42, 0.4, 16),
        (87.53, 87.87, 0.15, 17),
        (89.38, 90.15, 0.10, 67),
    ],
    "grid": [
        (41.43, 44.02, 1.5, 12),
        (60.69, 63.98, 1, 18),
        (65.70, 67.87, 1, 14),
        (68.35, 69.07, 0.25, 16),
        (69.69, 70.56, 0.2, 40),
    ],
}
COLORS = base.COLORS
MARKS = base.MARKS


def series(label, values, i=0, style="-"):
    vals = np.array(list(values), float)
    assert vals.shape == (len(BITS),) and np.isfinite(vals).all()
    return label, vals, i, style


def plot(
    name, title, curves, xlabel, ylabel="AP", axisname=None, limits=None, zero=False
):
    fig, ax = plt.subplots(figsize=(9, 7.4))
    fig.subplots_adjust(left=0.122, right=0.97, top=0.852, bottom=0.112)
    fig.suptitle(title, y=0.974, fontsize=17, weight="bold")
    vals = np.stack([c[1] for c in curves])
    if axisname:
        base.RANGES["widths-" + axisname] = BANDS[axisname]
        base.axis(ax, "widths-" + axisname, vals)
    elif limits:
        ax.set_ylim(*limits)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=10))
    else:
        base.axis(ax, "widths-" + name, vals)
    ax.set_xlim(8.16, 3.84)
    ax.set_xticks(BITS, [f"A{b}" for b in BITS])
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5dce3", lw=0.75, ls="--")
    ax.grid(axis="x", color="#e0e6ec", lw=0.70, ls=":")
    ax.tick_params(direction="out", pad=5, length=4)
    if zero:
        ax.axhline(0, ls="--", color="#8294a5", lw=1, zorder=1)
    for idx, (label, data, i, style) in enumerate(curves):
        # A larger outer marker leaves coincident observations visible.
        size = 6.3 if len(curves) > 3 else 6.0 + idx * 1.45
        ax.plot(
            BITS,
            data,
            label=label,
            color=COLORS[i],
            lw=1.85 if idx == 0 else 1.65,
            marker=MARKS[i],
            ms=size,
            ls=style,
            mec="white",
            mew=0.73,
            zorder=10 - idx,
        )
    legend = fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.53, 0.93),
        ncols=len(curves),
        columnspacing=1.38,
        handlelength=2.30,
        handletextpad=0.5,
        frameon=False,
        fontsize=10.8 if len(curves) < 5 else 10.4,
    )
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert (
        legend.get_window_extent(rend).y0 > ax.bbox.ymax
        and legend.get_window_extent(rend).x1 < fig.bbox.xmax
    )
    boxes = [t.get_window_extent(rend) for t in ax.get_yticklabels()]
    assert all(x.y1 + 1 < y.y0 for x, y in pairwise(boxes)), (
        name,
        [t.get_text() for t in ax.get_yticklabels()],
    )
    for v in vals:
        pos = ax.transData.transform(np.array([BITS, v]).T)
        assert all(ax.bbox.contains(*q) for q in pos)
    return fig


def load(file):
    return p.rows(OUT / (file + ".csv"))


def det_charts():
    y = {(r["scope"], int(r["bits"])): r for r in load("detectors")}
    tasks = [
        ("person_ap", "Person", "person_AP", "COCO val2017"),
        ("ball_ap", "Ball", "bbat_ball_AP", "BBAT validation"),
        ("bat_ap", "Bat", "bbat_bat_AP", "BBAT validation"),
    ]

    def get(metric, scope="uniform"):
        return np.array([float(y[scope, b][metric]) for b in BITS])

    x = "YOLO activation precision"
    curves = [
        series(f"{what} ({source.split()[0]})", get(k) - get(k)[0], i)
        for i, (_, what, k, source) in enumerate(tasks)
    ]
    yield (
        "yolo_delta",
        plot(
            "yolo_delta",
            "Detection AP change (fixed YOLO C6 PTQ)",
            curves,
            x,
            "AP change from A8 (points)",
            "yolo_delta",
            zero=True,
        ),
    )
    for name, what, k, source in tasks:
        curves = [
            series("Inputs and features", get(k)),
            series("Conv inputs only", get(k, "input"), 1, "--"),
        ]
        yield (
            name,
            plot(
                name,
                f"{what} AP (YOLO C6 PTQ, {source})",
                curves,
                x,
                "Box AP (IoU 0.50–0.95)",
                name,
            ),
        )


def pose_charts():
    t = load("one_at_a_time")
    assert list(map(int, [r["bits"] for r in t])) == list(BITS)
    for k in ("AP", "AP50", "AP75"):
        name = "pose_" + k.lower()
        curves = [
            series(label, [r[tag + "_" + k] for r in t], i)
            for i, (label, tag) in enumerate(
                [
                    ("Both models", "both"),
                    ("YOLO only", "yolo"),
                    ("MambaPose only", "mamba"),
                ]
            )
        ]
        yield (
            name,
            plot(
                name,
                f"Pose {k} (extended steps, COCO val2017)",
                curves,
                "Activation precision  (unchanged model at A8)",
                "Pose AP (OKS 0.50–0.95)"
                if k == "AP"
                else "Pose AP (OKS 0." + k[2:] + ")",
                name,
            ),
        )
    for change, other, source in (
        ("MambaPose", "YOLO", "change_mamba"),
        ("YOLO", "MambaPose", "change_yolo"),
    ):
        raw = load(source)
        curves = [
            series(
                other + f" A{level}",
                [r["AP"] for r in raw if int(r["fixed_bits"]) == level],
                i,
            )
            for i, level in enumerate(BITS)
        ]
        name = "grid_" + ("mamba" if change == "MambaPose" else "yolo")
        yield (
            name,
            plot(
                name,
                f"Pose AP by {change} precision (extended steps)",
                curves,
                change + " activation precision",
                "Pose AP (OKS 0.50–0.95)",
                "grid",
            ),
        )
    cost = load("simple")
    x = {
        (int(r["yolo_bits"]), int(r["pose_bits"])): float(r["byte_group_saving_pct"])
        for r in cost
    }
    curves = [
        series("Both models", [x[b, b] for b in BITS]),
        series("YOLO only", [x[b, 8] for b in BITS], 1),
        series("MambaPose only", [x[8, b] for b in BITS], 2),
    ]
    yield (
        "storage",
        plot(
            "storage",
            "Estimated activation write savings (fixed workload)",
            curves,
            "Activation precision  (unchanged model at A8)",
            "Reduction from A8 with byte-aligned groups (%)",
            limits=(-1, 43),
        ),
    )


def simple_charts():
    all_data = load("simple")
    for metric in ("AP", "AP50", "AP75"):
        name = "simple_" + metric.lower()
        x = {
            (int(r["yolo_bits"]), int(r["pose_bits"])): float(r[metric])
            for r in all_data
        }
        lines = [
            series("Both models", [x[b, b] for b in BITS]),
            series("YOLO only", [x[b, 8] for b in BITS], 1),
            series("MambaPose only", [x[8, b] for b in BITS], 2),
        ]
        ylabel = (
            "Pose AP (OKS 0.50–0.95)"
            if metric == "AP"
            else "Pose AP (OKS 0." + metric[2:] + ")"
        )
        yield (
            name,
            plot(
                name,
                f"Pose {metric} (simple layout, COCO val2017)",
                lines,
                "Activation precision  (unchanged model at A8)",
                ylabel,
                name,
            ),
        )
    z = {(int(r["yolo_bits"]), int(r["pose_bits"])): float(r["AP"]) for r in all_data}
    for tag, change, fixed in (
        ("simple_yolo", "YOLO", "MambaPose"),
        ("simple_mamba", "MambaPose", "YOLO"),
    ):
        lines = [
            series(
                fixed + f" A{level}",
                [z[b, level] if change == "YOLO" else z[level, b] for b in BITS],
                i,
            )
            for i, level in enumerate(BITS)
        ]
        yield (
            tag,
            plot(
                tag,
                f"Pose AP by {change} precision (simple layout)",
                lines,
                change + " activation precision",
                "Pose AP (OKS 0.50–0.95)",
                "simple_grid",
            ),
        )


def group_charts():
    cases = {
        (r["profile"], int(r["pose_bits"])): float(r["AP"]) for r in load("hardware")
    }

    def values(tag):
        return [cases[tag, b] for b in BITS]

    x = "MambaPose activation precision"
    y = "Pose AP (OKS 0.50–0.95)"
    title = "Pose AP by channel group (YOLO A7, extended steps)"
    curves = [
        series("4 channels per step", values("w4x")),
        series("16 channels per step", values("compact"), 1),
    ]
    yield "mamba_ap", plot("mamba_ap", title, curves, x, y, "mamba_ap")
    curves = [
        series("Extended steps", values("w4x")),
        series("Simple layout", values("w4n"), 1, ":"),
        series("Standard steps", values("w4s"), 2, "--"),
    ]
    yield (
        "step_ap",
        plot(
            "step_ap", "Pose AP by step range (fixed YOLO A7)", curves, x, y, "step_ap"
        ),
    )
    group_lines = [
        series(str(g) + " channels", values(tag), i)
        for i, (g, tag) in enumerate(
            ((4, "w4s"), (16, "grouped"), (8, "w8s"), (2, "w2s"))
        )
    ]
    yield (
        "groups",
        plot(
            "groups",
            "Pose AP by final group size (YOLO A7, standard steps)",
            group_lines,
            x,
            y,
            "groups",
        ),
    )
    t = load("crowdpose")
    curves = []
    for i, tag in enumerate(("w4x", "compact")):
        cases = {
            int(r["pose_bits"]): float(r["PCK"])
            for r in t
            if r["pose"].startswith(tag)
            and r["subset"] == "all"
            and float(r["threshold"]) == 0.1
        }
        curves.append(
            series(
                ("4" if tag == "w4x" else "16") + " channels per step",
                [cases[b] for b in BITS],
                i,
            )
        )
    yield (
        "crowdpose",
        plot(
            "crowdpose",
            "MambaPose PCK (CrowdPose val, fixed GT boxes)",
            curves,
            x,
            "PCK @ 0.10 (%)",
            "crowdpose",
        ),
    )


def save(preview=False):
    base.style()
    folder = p.WORK / "widths" / "preview" if preview else OUT / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    pages = []
    generators = [simple_charts, det_charts, pose_charts, group_charts]
    with PdfPages(
        (folder if preview else OUT) / "figures.pdf",
        metadata={
            "Title": "Activation precision | YOLO and MambaPose",
            "CreationDate": None,
            "ModDate": None,
        },
    ) as pdf:
        for g in generators:
            for name, fig in g():
                print(name, flush=True)
                assert name not in pages
                pages.append(name)
                fig.savefig(folder / (name + ".png"), dpi=85 if preview else 200)
                if not preview:
                    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})
                pdf.savefig(fig)
                plt.close(fig)
    return pages


if __name__ == "__main__":
    import sys

    save("--preview" in sys.argv)
