"""Plain Matplotlib plots of original-view AP. Data labels belong to the separate tables."""

import csv
from math import ceil, floor

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from head_plan import AP, BITS, DEST, METHODS, read, sha
from matplotlib.backends.backend_pdf import PdfPages

OUT = DEST / "figures"
TRIT = "三元權重"
STYLE = {
    "N": {"color": "#1663b2", "marker": "o", "ms": 5.7, "zorder": 4},
    "C": {
        "color": "#008563",
        "marker": "s",
        "ms": 5.0,
        "zorder": 4.5,
    },
    "LSQ": {
        "color": "#da7000",
        "marker": "^",
        "ms": 6.4,
        "zorder": 3,
    },
    "H": {"color": "#7545ac", "marker": "D", "ms": 5.0, "zorder": 4},
    "W": {
        "color": "#b43a55",
        "marker": "X",
        "ms": 5.4,
        "zorder": 3.5,
    },
    TRIT: {"color": "#273d54", "marker": "*", "ms": 13, "ls": "none", "zorder": 4},
}
TITLES = {"person_AP": "Person AP", "ball_AP": "Ball AP", "bat_AP": "Bat AP"}
INK = "#22364a"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "svg.hashsalt": "bbathead-ap",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    )


def ticks(a, b, step):
    return np.arange(ceil(a / step - 1e-8), floor(b / step + 1e-8) + 1) * step


# Axis breaks are only inserted in intervals with no measured AP.
# Each tuple is (lo, hi, major, minor, bottom, top) in ascending order.
BANDS = {
    "ball_AP": (
        (63.36, 63.73, 0.2, 0.05, 0.073, 0.139),
        (65.14, 67.08, 0.5, 0.10, 0.162, 0.348),
        (67.432, 67.664, 0.02, 0.005, 0.371, 0.693),
        (67.784, 68.14, 0.05, 0.01, 0.716, 1.0),
    ),
    "bat_AP": (
        (72.94, 74.06, 0.5, 0.1, 0.073, 0.129),
        (76.58, 78.66, 0.5, 0.1, 0.152, 0.263),
        (78.885, 79.079, 0.05, 0.01, 0.286, 0.451),
        (79.265, 79.48, 0.05, 0.01, 0.474, 0.584),
        (79.593, 79.888, 0.02, 0.005, 0.607, 1.0),
    ),
}


def sport_axis(ax, values, metric):
    center = round(values[TRIT, 3] * 2) / 2
    bands = ((center - 0.46, center + 0.46, 0.5, 0.1, 0, 0.05), *BANDS[metric])
    for (m, b), value in values.items():
        matches = [i for i, (lo, hi, *_) in enumerate(bands) if lo < value < hi]
        assert len(matches) == 1, (m, b, value)
        if b in (6, 7):
            assert bands[matches[0]][2] <= 0.05 and bands[matches[0]][3] <= 0.01
    limits = np.array([v for row in bands for v in row[:2]])
    slots = np.array([v for row in bands for v in row[4:]])
    assert np.all(np.diff(limits) > 0) and np.all(np.diff(slots) > 0)
    ax.set_yscale(
        "function",
        functions=(
            lambda y: np.interp(y, limits, slots),
            lambda h: np.interp(h, slots, limits),
        ),
    )
    ax.set_ylim(limits[0], limits[-1])
    major, minor, labels = [], [], []
    # Keep the double slashes on the spine, clear of the data lines.
    ax.spines["left"].set_visible(False)
    for index, (lo, hi, big, small, bottom, top) in enumerate(bands):
        lines = ticks(lo, hi, big)
        major.extend(lines)
        decimals = 1 if big >= 0.1 else 2
        labels.extend(f"{x:.{decimals}f}" for x in lines)
        if small:
            minor.extend(ticks(lo, hi, small))
        ax.plot(
            [0, 0],
            [bottom, top],
            transform=ax.transAxes,
            clip_on=False,
            color=INK,
            lw=0.85,
        )
        if index:
            mid = (bottom + bands[index - 1][-1]) / 2
            ax.plot(
                [0, 0],
                [mid - 0.005, mid + 0.005],
                transform=ax.transAxes,
                color=INK,
                marker=[(-1, -0.43), (1, 0.43)],
                ms=10,
                mew=1.3,
                clip_on=False,
                ls="none",
                zorder=9,
            )
    assert min(np.diff(np.interp(major, limits, slots))) > 0.023
    ax.set_yticks(major, labels)
    ax.set_yticks(minor, minor=True)
    ax.tick_params(axis="y", labelsize=10, which="major")
    ax.tick_params(axis="y", length=2.6, color="#8697a4", which="minor")
    assert all(
        np.isclose(
            ax.yaxis.get_transform()
            .inverted()
            .transform(ax.yaxis.get_transform().transform(v)),
            v,
        )
        for v in values.values()
    )


def flat_axis(ax, values):
    assert len(set(values.values())) == 1
    y = next(iter(values.values()))
    center = round(y, 3)
    ticks = center + np.arange(-3, 4) * 0.01
    ax.set_ylim(center - 0.033, center + 0.033)
    ax.set_yticks(ticks, [f"{v:.3f}" for v in ticks])


def plot_metric(data, metric):
    values = {k: float(row[metric]) for k, row in data.items()}
    label = data[TRIT, 3]["variant"]
    sport = metric != "person_AP"
    fig, ax = plt.subplots(figsize=(9.0, 10.2 if sport else 4.8))
    fig.subplots_adjust(
        left=0.135,
        right=0.97,
        bottom=0.085 if sport else 0.158,
        top=0.89 if sport else 0.78,
    )
    fig.suptitle(
        f"{TITLES[metric]} (fixed Backbone C6, Neck H5, Person Head C7)",
        y=0.98 if sport else 0.97,
        fontsize=18,
        fontweight="bold",
    )
    ax.set_xlim(7.18, 2.82)
    ax.set_xticks([7, 6, 5, 4, 3], [f"{i}b" for i in (*BITS, 3)])
    ax.set_xlabel("Ball & Bat Head weight precision", labelpad=10)
    ax.set_ylabel("AP (IoU 0.50–0.95)", labelpad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls="--", color="#d5dce3", lw=0.75)
    ax.grid(axis="x", ls=":", color="#e0e6ec", lw=0.75)
    ax.tick_params(direction="out", pad=5)
    if sport:
        sport_axis(ax, values, metric)
        for method in METHODS:
            # Put all markers above all paths so close pairs keep both shapes.
            style = STYLE[method]
            ys = [values[method, b] for b in BITS]
            ax.plot(
                BITS,
                ys,
                label=method,
                ls="-",
                lw=1.65,
                mec="white",
                mew=0.65,
                markevery=[],
                **style,
            )
            ax.scatter(
                BITS,
                ys,
                marker=style["marker"],
                s=style["ms"] ** 2,
                color=style["color"],
                edgecolor="white",
                linewidth=0.65,
                zorder=6,
            )
    else:
        flat_axis(ax, values)
        # All 21 Person APs and person output fingerprints coincide.
        ax.plot(
            BITS,
            [values["N", b] for b in BITS],
            marker="o",
            color="#1663b2",
            lw=1.7,
            mec="white",
            mew=0.7,
            ms=6,
            label="N, C, LSQ, H, W  (identical AP)",
        )
    ax.plot(3, values[TRIT, 3], label=label + " (ternary)", **STYLE[TRIT])
    legend = fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.53, 0.939 if sport else 0.885),
        frameon=False,
        ncol=6 if sport else 2,
        columnspacing=1.55,
        handlelength=2.35,
        handletextpad=0.48,
        fontsize=11,
    )
    drawn = [a for a in ax.get_lines() if not a.get_label().startswith("_")]
    assert len(drawn) == (6 if sport else 2)
    for i, m in enumerate(METHODS):
        line = drawn[i if sport else 0]
        assert list(line.get_xdata()) == list(BITS)
        assert list(line.get_ydata()) == [values[m, b] for b in BITS]
    assert list(drawn[-1].get_data()[0]) == [3] and list(drawn[-1].get_data()[1]) == [
        values[TRIT, 3]
    ]
    fig.canvas.draw()
    assert legend.get_window_extent().y0 > ax.get_window_extent().y1
    return fig


def table(data, sport=True):
    zone = "Ball & Bat Head" if sport else "Backbone"
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.097, top=0.884)
    ax.axis("off")
    fig.text(0.046, 0.948, zone + " AP", fontsize=19, weight="bold")
    config = (
        "Backbone C6   /   Neck H5   /   Person Head C7   /   Ball & Bat Head varies"
        if sport
        else "Backbone varies   /   Neck W8   /   Person Head W8   /   Ball & Bat Head W8"
    )
    fig.text(0.046, 0.914, "YOLO S16    ·    " + config, fontsize=10.4)
    keys = (*AP, "mirror_ball_AP", "mirror_bat_AP", "selection_loss") if sport else AP
    heads = (
        ["Bits", "Method", "Person AP", "Ball AP", "Bat AP"]
        + (["Ball flip", "Bat flip", "Loss ↓"] if sport else [])
        + ["MiB"]
    )
    widths = (
        [0.07, 0.115, 0.138, 0.116, 0.117, 0.115, 0.115, 0.102, 0.112]
        if sport
        else [0.10, 0.19, 0.187, 0.18, 0.18, 0.163]
    )
    body = []
    for row in data:
        body.append(
            [
                str(row["bits"]) + "b",
                row["variant"] or row["method"],
                *(f"{float(row[k]):.3f}" for k in keys),
                f"{int(row['qms_bytes']) / 1048576:.3f}",
            ]
        )
    height = (1 + len(body)) / 23
    grid = ax.table(
        cellText=body,
        colLabels=heads,
        colWidths=widths,
        cellLoc="center",
        bbox=(0, 1 - height, 1, height),
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(9.7 if sport else 11)
    for (i, j), cell in grid.get_celld().items():
        cell.set_linewidth(0.5)
        cell.set_edgecolor("white")
        if i == 0:
            cell.set_facecolor("#223b51")
            cell.set_text_props(color="white", weight="bold")
            continue
        row = data[i - 1]
        b = int(row["bits"])
        cell.set_facecolor(
            "#dfe6ee" if b == 8 else ("#f0f4f8" if b % 2 == 1 else "white")
        )
        if j == 1:
            cell.set_text_props(
                weight="bold", color=STYLE[row["method"]]["color"] if b < 8 else INK
            )
        if b in BITS and 2 <= j < 2 + len(keys):
            k = keys[j - 2]
            vals = {float(r[k]) for r in data if int(r["bits"]) == b}
            winner = min(vals) if k == "selection_loss" else max(vals)
            if len(vals) > 1 and float(row[k]) == winner:
                cell.set_facecolor("#d2eee6")
                cell.set_text_props(weight="bold")
    y = 0.884 - height * (0.884 - 0.097) - 0.025
    for line in (
        (
            "Person, Ball and Bat AP use original images. Ball flip and Bat flip are AP after horizontal reflection.",
            "Loss measures drops in seven sports metrics against all-W8, using 65% original and 35% flipped views.",
        )
        if sport
        else (
            "The other three regions use W8. These results are the initial Backbone comparison.",
        )
    ) + (
        "Green marks the best value per bit group. MiB covers the entire compressed detector.",
        "The 3b row is the selected ternary candidate. Feature codes use 8 bits.",
    ):
        fig.text(0.046, y, line, fontsize=9.2, color="#445568")
        y -= 0.0175
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for cell in grid.get_celld().values():
        assert (
            cell.get_text().get_window_extent(renderer).width
            < cell.get_window_extent(renderer).width
        )
    return fig


def main():
    style()
    source = DEST / "results.csv"
    selected = rows(source)
    data = {(row["method"], int(row["bits"])): row for row in selected}
    expected = {(m, b) for m in METHODS for b in BITS} | {(TRIT, 3)}
    assert len(data) == len(selected) == len(expected) and set(data) == expected
    control = rows(DEST / "audit/comparison.csv")[0]
    proof = read(DEST / "audit/evidence.json")
    assert (
        control["run"] == "w8"
        and data[TRIT, 3]["variant"] == proof["ternary_winner"]
        and sha(source) == proof["results_csv_sha256"]
        and sha(DEST / "backbone.csv") == proof["backbone_csv_sha256"]
    )
    back_ctrl = dict(
        method="W",
        bits=8,
        variant="",
        qms_bytes=proof["reference_qms_bytes"],
        **proof["all_w8"]["dev"],
    )
    OUT.mkdir(exist_ok=True)
    meta = {"Creator": "Matplotlib", "CreationDate": None}
    with PdfPages(DEST / "bbathead_ap.pdf", metadata=meta) as pdf:
        for k in ("ball_AP", "bat_AP", "person_AP"):
            fig = plot_metric(data, k)
            stem = OUT / k.lower()
            info = {"Description": f"{k} {sha(source)}"}
            fig.savefig(stem.with_suffix(".png"), dpi=205, metadata=info)
            fig.savefig(stem.with_suffix(".svg"), metadata={**info, "Date": None})
            pdf.savefig(fig)
            plt.close(fig)
    with PdfPages(DEST / "tables.pdf", metadata=meta) as pdf:
        for sport, records in (
            (True, [control, *selected]),
            (False, [back_ctrl, *rows(DEST / "backbone.csv")]),
        ):
            fig = table(records, sport)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
