"""Draw one Matplotlib chart per region and target. Tables have their own PDF."""

import csv

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager
from plan import AP, BITS, DEST, FAMILIES, digest

OUT = DEST / "figures"
TRIT = "三元權重"
COLORS = {
    "N": "#1663b2",
    "C": "#008563",
    "LSQ": "#da7000",
    "H": "#7545ac",
    "W": "#b43a55",
    TRIT: "#273d54",
}
MARKERS = {"N": "o", "C": "s", "LSQ": "^", "H": "D", "W": "X", TRIT: "*"}
NAMES = {"person_AP": "Person AP", "ball_AP": "Ball AP", "bat_AP": "Bat AP"}
TITLE = {"neck": "Neck（Backbone 固定 C6）", "backbone": "Backbone"}
# Use a TrueType face for both scripts when possible. Some PDF readers reject
# CFF-based Noto collections embedded as TrueType by older Matplotlib versions.
FONTS = {font.name for font in fontManager.ttflist}
CJK_NAMES = (
    "Droid Sans Fallback",
    "Microsoft JhengHei",
    "PingFang TC",
    "Noto Sans CJK TC",
    "Noto Sans CJK JP",
    "Noto Sans CJK SC",
)
CJK = next((name for name in CJK_NAMES if name in FONTS), None)
if not CJK:
    raise RuntimeError(
        "重畫圖表需要中文字型，請安裝 Droid Sans Fallback 或 Noto Sans CJK TC。"
    )
FONT = FontProperties(family=["DejaVu Sans", CJK])
mpl.rcParams.update(
    {
        "font.size": 11,
        "svg.hashsalt": "neck-ap",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 3 if CJK.startswith("Noto Sans CJK") else 42,
    }
)


def load(zone):
    with (DEST / (zone + ".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    values = {(r["method"], int(r["bits"])): r for r in rows}
    expected = {(m, b) for m in FAMILIES[zone] for b in BITS} | {(TRIT, 3)}
    assert set(values) == expected and len(values) == len(rows)
    return values


# AP limits, major tick step and top of each band, from low to high. Leave
# more space for the 6b and 7b clusters without moving any measured points.
RANGES = {
    ("backbone", "person_AP"): (
        (50.28, 51.22, 0.5, 0.195),
        (56.65, 59.48, 0.5, 0.425),
        (59.85, 60.74, 0.1, 1),
    ),
    ("backbone", "ball_AP"): (
        (54.32, 55.69, 0.5, 0.195),
        (61.48, 67.62, 1, 0.425),
        (67.86, 68.94, 0.1, 1),
    ),
    ("backbone", "bat_AP"): (
        (70.08, 71.18, 0.5, 0.195),
        (76.69, 78.08, 0.5, 0.425),
        (79.05, 80.37, 0.1, 1),
    ),
    ("neck", "person_AP"): (
        (52.55, 54.45, 0.5, 0.18),
        (58.65, 58.94, 0.1, 0.34),
        (59.23, 59.87, 0.2, 0.465),
        (59.95, 60.54, 0.05, 1),
    ),
    ("neck", "ball_AP"): (
        (62.86, 63.17, 0.1, 0.18),
        (66.88, 67.44, 0.1, 0.37),
        (67.49, 67.67, 0.05, 0.605),
        (67.72, 68.26, 0.05, 1),
    ),
    ("neck", "bat_AP"): (
        (73.45, 74.68, 0.5, 0.18),
        (78.28, 79.56, 0.2, 0.425),
        (79.63, 80.4, 0.1, 1),
    ),
}


def broken_axis(ax, zone, metric, values):
    bands = RANGES[zone, metric]
    tri = values[TRIT, 3]
    assert tri < bands[0][0] - 1
    assert all(
        any(lo < v < hi for lo, hi, _, _ in bands)
        for (_, b), v in values.items()
        if b >= 4
    )
    limits = [tri - 0.6, tri + 0.6]
    slots = [0.0, 0.07]
    ticks, minor = [tri], []
    for lo, hi, step, top in bands:
        limits.extend([lo, hi])
        slots.extend([slots[-1] + 0.021, top])
        for dest, spacing in (
            (ticks, step),
            (minor, step / 5 if step <= 0.1 else step / 2),
        ):
            idx = np.arange(
                np.ceil(lo / spacing - 1e-8), np.floor(hi / spacing + 1e-8) + 1
            )
            dest.extend(idx * spacing)
    assert np.all(np.diff(limits) > 0) and np.all(np.diff(slots) > 0)
    ax.set_yscale(
        "function",
        functions=(
            lambda y: np.interp(y, limits, slots),
            lambda y: np.interp(y, slots, limits),
        ),
    )
    labels = [f"{tri:.3f}"] + [f"{v:.2f}".rstrip("0").rstrip(".") for v in ticks[1:]]
    ax.set_yticks(ticks, labels)
    ax.set_yticks(minor, minor=True)
    ax.set_ylim(limits[0], limits[-1])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5dce3", lw=0.75, linestyle="--")
    ax.grid(axis="x", color="#e0e6ec", lw=0.7, linestyle=":")
    # Only the spine is broken. Never draw a mask over the data paths.
    ax.spines["left"].set_visible(False)
    for i in range(0, len(slots), 2):
        ax.plot(
            [0, 0],
            slots[i : i + 2],
            transform=ax.transAxes,
            color="#526379",
            lw=0.85,
            clip_on=False,
        )
        if i:
            mid = (slots[i - 1] + slots[i]) / 2
            ax.plot(
                [0, 0],
                [mid - 0.006, mid + 0.006],
                ls="none",
                marker=[(-1, -0.43), (1, 0.43)],
                ms=10,
                mew=1.35,
                color="#26364B",
                transform=ax.transAxes,
                clip_on=False,
            )


def chart(zone, rows, metric):
    fig, ax = plt.subplots(figsize=(9, 8.35))
    fig.subplots_adjust(left=0.118, right=0.974, bottom=0.095, top=0.875)
    values = {k: float(r[metric]) for k, r in rows.items()}
    broken_axis(ax, zone, metric, values)
    for m in FAMILIES[zone]:
        ax.plot(
            BITS,
            [values[m, b] for b in BITS],
            color=COLORS[m],
            ls="-",
            marker=MARKERS[m],
            label=m,
            lw=1.65,
            ms=5.6 if m in ("W", "LSQ") else 5.1,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder={"N": 4, "C": 3.5, "H": 3}.get(m, 2),
        )
    y = values[TRIT, 3]
    variant = rows[TRIT, 3]["variant"] + " (ternary)"
    ax.plot(
        3,
        y,
        marker=MARKERS[TRIT],
        color=COLORS[TRIT] if zone == "neck" else "#7552a8",
        label=variant,
        ms=13,
        linestyle="none",
    )
    ax.set_xticks([7, 6, 5, 4, 3], ["7b", "6b", "5b", "4b", "3b"])
    ax.set_xlim(7.18, 2.82)
    ax.set_xlabel(f"{zone.title()} weight precision", fontsize=13, labelpad=9)
    ax.set_ylabel("AP (IoU 0.50–0.95)", fontsize=13, labelpad=9)
    ax.tick_params(direction="out", pad=5, length=4, colors="#263442")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="y", which="minor", length=2.5, color="#8996a3")
    ax.spines["bottom"].set_color("#263442")
    context = " (fixed Backbone C6)" if zone == "neck" else ""
    fig.suptitle(NAMES[metric] + context, fontsize=18, weight="bold", y=0.98)
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=len(FAMILIES[zone]) + 1,
        frameon=False,
        columnspacing=1.7,
        handlelength=2.5,
        handletextpad=0.55,
        fontsize=12,
    )
    # Match each artist to its original data coordinates, before axis breaks.
    plotted = {
        (l.get_label(), int(x)): float(y)
        for l in ax.get_lines()
        if not l.get_label().startswith("_")
        for x, y in zip(l.get_xdata(), l.get_ydata(), strict=True)
    }
    assert plotted == {
        (variant if m == TRIT else m, b): v for (m, b), v in values.items()
    }
    return fig


def table(zone, rows):
    seq = [(m, b) for b in BITS for m in FAMILIES[zone]] + [(TRIT, 3)]
    body = []
    for m, b in seq:
        row = rows[m, b]
        body.append(
            [
                str(b) + "b",
                row["variant"] or m,
                *(f"{float(row[k]):.3f}" for k in AP),
                f"{int(row['qms_bytes']) / 1048576:.3f}",
            ]
        )
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    fig.subplots_adjust(left=0.055, right=0.945, top=0.91, bottom=0.065)
    ax.axis("off")
    fig.suptitle(
        f"YOLO S16   ·   {TITLE[zone]}   ·   原圖偵測 AP",
        y=0.963,
        fontproperties=FONT,
        fontsize=17,
    )
    height = (len(body) + 1) / 23
    grid = ax.table(
        cellText=body,
        colLabels=["位元數", "方法", "人框 AP", "球 AP", "球棒 AP", "容量 (MiB)"],
        colWidths=[0.12, 0.15, 0.18, 0.18, 0.18, 0.19],
        cellLoc="center",
        bbox=[0, 1 - height, 1, height],
    )
    grid.auto_set_font_size(False)
    for (i, j), cell in grid.get_celld().items():
        cell.set_linewidth(0.5)
        cell.set_edgecolor("#DCE3EB")
        if i == 0:
            cell.set_facecolor("#253E59")
            cell.get_text().set_fontproperties(FONT)
            cell.get_text().set_color("white")
        elif body[i - 1][0] in ("6b", "4b"):
            cell.set_facecolor("#F1F5F9")
        cell.get_text().set_fontsize(11.5)
    ax.text(
        0,
        1 - height - 0.03,
        "整顆 YOLO 權重包的無損壓縮容量。3b 僅列三元候選中勝出的方法。",
        fontproperties=FONT,
        fontsize=10.5,
        va="top",
        color="#43566A",
    )
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    meta = {"CreationDate": None, "Creator": "Matplotlib"}
    with (
        PdfPages(DEST / "ap.pdf", metadata=meta) as charts,
        PdfPages(DEST / "tables.pdf", metadata=meta) as tables,
    ):
        for zone in ("neck", "backbone"):
            rows = load(zone)
            source_hash = digest(DEST / (zone + ".csv"))
            for metric in AP:
                fig = chart(zone, rows, metric)
                stem = OUT / f"{zone}_{metric.lower()}"
                info = {"Description": f"{zone} {metric} {source_hash}"}
                fig.savefig(stem.with_suffix(".png"), dpi=180, metadata=info)
                fig.savefig(stem.with_suffix(".svg"), metadata={**info, "Date": None})
                charts.savefig(fig)
                plt.close(fig)
            fig = table(zone, rows)
            tables.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
