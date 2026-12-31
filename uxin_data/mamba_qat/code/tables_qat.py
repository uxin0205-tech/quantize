"""Compact, independent numerical tables for the mean and the seed-level controls."""

import argparse
from statistics import mean

from figures import INK, LIGHT, TEXT, PdfPages, plt
from publication import Y_SHORT, View, band, delta, read

TEAL = "#086d61"
MINT = "#dff4ed"
SOFT = "#edf4fa"


def panel(page, title, caption, note):
    fig, ax = plt.subplots(figsize=(12.0, 8.22))
    fig.subplots_adjust(left=0.046, right=0.954, top=0.97, bottom=0.03)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0, 0.961, "MambaPose  /  QAT", color=TEAL, size=11, weight="bold")
    ax.text(
        1,
        0.961,
        f"COCO val2017      /      {page:02d}",
        ha="right",
        color=TEXT,
        size=10,
    )
    ax.text(0, 0.903, title, color=INK, size=18.5, weight="bold")
    ax.text(0, 0.859, caption, color=TEXT, size=10.3)
    ax.plot([0, 1], [0.060, 0.060], lw=0.65, color="#b4c5cf")
    ax.text(0, 0.026, note, color=TEXT, size=9.4)
    return fig, ax


def table(
    ax,
    head,
    w,
    values,
    *,
    top=0.823,
    bottom=0.094,
    first=2,
    breaks=(),
    highlights=(),
    font=10.5,
):
    from itertools import accumulate

    from matplotlib.patches import Rectangle

    assert all(len(x) == len(w) == len(head) for x in values)
    edges = [0, *accumulate(v / sum(w) for v in w)]
    step = (top - bottom) / (len(values) + 1.26)

    def cell(i, center, value, *, heading=False, accent=False):
        align = "left" if i < first else "center"
        x = edges[i] + 0.010 if align == "left" else (edges[i] + edges[i + 1]) / 2
        ink = "white" if heading else (TEAL if accent else INK)
        ax.text(
            x,
            center,
            value,
            color=ink,
            weight="bold" if heading or accent else "normal",
            ha=align,
            va="center",
            size=font - 0.7 if heading else font,
        )

    split = top - 1.26 * step
    ax.add_patch(Rectangle((0, split), 1, 1.26 * step, fc=INK, ec="none"))
    for i, h in enumerate(head):
        cell(i, (top + split) / 2, h, heading=True)
    for j, row in enumerate(values):
        y = split - (j + 1) * step
        if j % 2 == 1:
            ax.add_patch(Rectangle((0, y), 1, step, fc=LIGHT, ec="none"))
        for i, x in enumerate(row):
            hi = (j, i) in highlights
            if hi:
                ax.add_patch(
                    Rectangle(
                        (edges[i], y), edges[i + 1] - edges[i], step, fc=MINT, ec="none"
                    )
                )
            cell(i, y + 0.5 * step, x, accent=hi)
        if j in breaks:
            ax.plot([0, 1], [y + step, y + step], c="#adbdca", lw=0.68)
    ax.plot([0, 1], [bottom, bottom], c="#adbdca", lw=0.6)


def region(row):
    return [
        row["scope"] if row["method"] in ("PTQ", "Fixed Code") else "",
        row["method"],
    ]


def marks(data, metrics):
    return [
        (max(range(len(data)), key=lambda i: data[i][key]), col)
        for col, key in metrics.items()
    ]


def poses(v):
    fig, ax = panel(
        1,
        "Pose AP by MambaPose training method",
        "5,000 images   ·   11,008 person crops   ·   3 seeds per training method   ·   Best mean in each AP column is shaded",
        "Δ AP is relative to PTQ. Intervals use 10,000 paired image resamples. Wins count seeds above PTQ. PCK uses all labelled wrists.",
    )
    values = []
    for r in v.pose:
        fitted = r["group"] != "ptq"
        values.append(
            [
                *region(r),
                *[f"{r[k]:.4f}" for k in ("AP", "AP50", "AP75")],
                delta(r["delta"]) if fitted else "—",
                band(r) if fitted else "—",
                f"{r['wins']} / 3" if fitted else "—",
                f"{r['wrists']:.3f}",
            ]
        )
    table(
        ax,
        [
            "QAT scope",
            "Method",
            "AP",
            "AP50",
            "AP75",
            "Δ AP",
            "95% interval for Δ AP",
            "Wins",
            "Wrist PCK",
        ],
        [1.4, 1.35, 0.94, 0.94, 0.94, 0.96, 2.16, 0.74, 1.05],
        values,
        breaks=range(1, len(values), 3),
        highlights=marks(v.pose, {2: "AP", 3: "AP50", 4: "AP75"}),
    )
    return fig


def matrix(v):
    fig, ax = panel(
        2,
        "Pose AP  /  Detector and pose model combinations",
        "Each detector column uses its own person crops. The two QAT columns use the original learning rate and one twentieth of it.",
        "Δ is measured from both models in PTQ. A cell averages 1, 3 or 9 pairings. The 9 cross-seed pairs share models.",
    )
    values = []
    marks = []
    for j, r in enumerate(v.pose):
        cells = region(r)
        for i, y in enumerate(Y_SHORT):
            q = v.by[y, r["group"]]
            if q["AP"] == max(a["AP"] for a in v.info if a["yolo"] == y):
                marks.append((j, 2 + i * 2))
            cells.extend([f"{q['AP']:.4f}", delta(q["delta"]) if q["n"] > 1 else "—"])
        values.append(cells)
    table(
        ax,
        ["QAT scope", "Method", "PTQ", "Δ", "QAT", "Δ", "QAT × 1/20", "Δ"],
        [1.35, 1.42, 1.14, 1, 1.17, 1, 1.25, 1],
        values,
        breaks=range(1, len(values), 3),
        highlights=marks,
    )
    return fig


def detectors(v):
    fig, ax = panel(
        3,
        "Person, ball and bat detection",
        "COCO val2017 includes 5,000 images. The pose columns below use the same N5 / N6 / H5 / N7 PTQ model.",
        "COCO sports ball includes multiple sports. BBAT measures baseball scenes. MLB evaluates the ball on 408 test images.",
    )
    records = [v.pairs[r["detector"], "ptq"] for r in v.box]
    table(
        ax,
        [
            "Detector",
            "Training",
            "Person AP",
            "Ball AP",
            "Bat AP",
            "Crops",
            "Pose AP",
            "Pose AP50",
            "Pose AP75",
        ],
        [1.65, 1.42, 1.06, 0.92, 0.92, 0.87, 1, 1.12, 1.12],
        [
            [
                r["detector"],
                Y_SHORT[r["yolo"]],
                *[f"{r[k]:.4f}" for k in ("person_AP", "coco_ball_AP", "coco_bat_AP")],
                f"{r['boxes']:,}",
                *[f"{r[k]:.4f}" for k in ("AP", "AP50", "AP75")],
            ]
            for r in records
        ],
        bottom=0.519,
        breaks=(1, 4),
        font=10.2,
    )
    ax.text(0, 0.447, "BBAT  /  683 baseball images", weight="bold", size=13)
    table(
        ax,
        [
            "Detector",
            "Ball AP",
            "Ball AP50",
            "Ball AP75",
            "Bat AP",
            "Bat AP50",
            "Bat AP75",
            "Ends (%)",
            "MLB ball AP",
        ],
        [1.64, 1, 1.1, 1.08, 1, 1.1, 1.08, 1, 1.24],
        [
            [
                r["detector"],
                *[
                    f"{r[k]:.4f}"
                    for k in (
                        "ball_AP",
                        "ball_AP50",
                        "ball_AP75",
                        "bat_AP",
                        "bat_AP50",
                        "bat_AP75",
                        "endpoints",
                        "mlb_AP",
                    )
                ],
            ]
            for r in records
        ],
        top=0.410,
        bottom=0.101,
        first=1,
        breaks=(1, 4),
        font=10.2,
    )
    return fig


def fit(v):
    fig, ax = panel(
        4,
        "QAT  /  Learning rates and integer weights",
        "All models start from N5 / N6 / H5 / N7 PTQ. Rates are selected on a separate check split. The last of 8 epochs is retained.",
        "Code and scale changes refer to active regions. Error compares the normalized vector MSE with its initial value. GT AP uses 586 images.",
    )
    tr = read(v.out / "audit/training.csv")
    values = []
    for r in v.pose[1:]:
        group = [q for q in tr if q["group"] == r["group"]]
        assert (
            len(group) == 3
            and len({(q["weight_lr"], q["step_lr"]) for q in group}) == 1
        )
        first = group[0]
        codes, steps = [
            mean(q[k] for q in group) for k in ("code_pct", "multiplier_pct")
        ]
        error = 100 * mean(
            q["final_vector_nmse"] / q["initial_vector_nmse"] - 1 for q in group
        )
        values.append(
            [
                *region(r),
                *[
                    f"{first[k]:g}" if first[k] else "—"
                    for k in ("weight_lr", "step_lr")
                ],
                str(first["matrices"]),
                f"{codes:.3f}",
                f"{steps:.3f}",
                f"{error:+.2f}",
                f"{r['gt_AP']:.4f}",
            ]
        )
    table(
        ax,
        [
            "QAT scope",
            "Method",
            "Weight LR",
            "Scale LR",
            "Matrices",
            "Codes (%)",
            "Scales (%)",
            "Δ Error (%)",
            "GT AP",
        ],
        [1.46, 1.4, 1.05, 1.07, 0.9, 1, 1.05, 1.10, 1],
        values,
        breaks=range(3, len(values), 3),
        font=10.2,
    )
    return fig


def sports(v):
    fig, ax = panel(
        5,
        "Pose in sports scenes",
        "97 images with baseball bats and 169 with sports balls. Both subsets score every person in the frame. They share 32 images.",
        "Arm PCK pools labelled wrists and elbows. The 95% interval is for the difference from PTQ on bat images. Subset results are exploratory.",
    )
    values = []
    for r in v.pose:
        b = v.slices["baseball bat", "PTQ", r["group"]]
        s = v.slices["sports ball", "PTQ", r["group"]]
        values.append(
            [
                *region(r),
                f"{b['AP']:.4f}",
                f"{b['arms']:.4f}",
                delta(b["delta_arms"]) if b["n"] > 1 else "—",
                band(b, "arms") if b["n"] > 1 else "—",
                f"{s['AP']:.4f}",
                f"{s['arms']:.4f}",
            ]
        )
    table(
        ax,
        [
            "QAT scope",
            "Method",
            "Bat scene AP",
            "Arm PCK",
            "Δ PCK",
            "95% interval",
            "Ball scene AP",
            "Arm PCK",
        ],
        [1.4, 1.36, 1.24, 1, 1, 2.05, 1.28, 1.02],
        values,
        breaks=range(1, len(values), 3),
        font=10.0,
    )
    return fig


def export(v):
    with PdfPages(
        v.out / "tables.pdf",
        metadata={"Title": "MambaPose QAT / Results", "CreationDate": None},
    ) as pdf:
        for page in (poses, matrix, detectors, fit, sports):
            fig = page(v)
            pdf.savefig(fig)
            if page == poses:
                fig.savefig(v.out / "ap_table.png", dpi=170)
            plt.close(fig)
    print("5 tables", v.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview", action="store_true")
    export(View(cli.parse_args().preview))
