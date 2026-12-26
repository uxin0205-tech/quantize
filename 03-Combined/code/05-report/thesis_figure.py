"""Render paired estimates directly from the 06 CPU study."""

import csv

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

from .thesis_replay import OUT

INK, SLATE, TEAL, BLUE = "#172D44", "#4A6274", "#007C72", "#345DA7"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
NORMAL, BOLD = (FontProperties(fname=FONT + x + ".ttc") for x in ("Regular", "Bold"))
mpl.rcParams.update({"axes.unicode_minus": True})


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return {r["comparison"]: r for r in csv.DictReader(f)}


def label(fig, x, y, value, size, bold=False, shade=INK, ha="left"):
    fig.text(
        x,
        y,
        value,
        ha=ha,
        va="center",
        fontsize=size,
        color=shade,
        fontproperties=BOLD if bold else NORMAL,
    )


def panel(fig, title, top, entries, limits, ticks):
    label(fig, 0.047, top, title, 13, True)
    label(fig, 0.954, top, "AP 差與 95% 區間", 10, True, SLATE, "right")
    dy = 0.050
    y = top - 0.032
    ax = fig.add_axes([0.345, y - len(entries) * dy, 0.337, len(entries) * dy])
    ax.set_xlim(*limits)
    ax.set_ylim(len(entries) - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(labelsize=9, colors=SLATE, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#DCE4E8", lw=0.7)
    ax.axvline(0, color=SLATE, lw=1)
    for i, (txt, r, key, color) in enumerate(entries):
        mid, lo, hi = (float(r[key + s]) for s in ("", "_lo", "_hi"))
        ax.plot([lo, hi], [i, i], color=color, lw=2.0, marker="|", markersize=7)
        ax.scatter([mid], [i], s=49, color=color, zorder=4, edgecolor="white", lw=0.65)
        pos = y - (i + 0.5) * dy
        label(fig, 0.047, pos, txt, 10, shade=INK)
        fig.text(
            0.954,
            pos,
            f"{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]",
            ha="right",
            va="center",
            fontfamily="DejaVu Sans Mono",
            fontsize=9.5,
            color=INK,
        )


def main():
    effects, swaps = rows("effects"), rows("swap")
    fig = plt.figure(figsize=(9.5, 9.4), facecolor="white")
    label(fig, 0.047, 0.95, "量化方法對串接 Pose AP 的影響", 19, True)
    label(
        fig,
        0.047,
        0.903,
        "COCO val2017 的 5,000 張影像，逐張偵測、逐人估姿。正值表示改動後的 AP 較高。",
        10.6,
        shade=SLATE,
    )
    panel(
        fig,
        "A    同位元更換權重量化方法",
        0.831,
        [
            ("YOLO 融合區　W4 → T4", effects["Y_T4_W4"], "pose", TEAL),
            ("YOLO 融合區　LSQ4 → T4", effects["Y_T4_LSQ4"], "pose", TEAL),
            ("M04 前三區　W4 → T4", effects["M_T4_W4"], "pose", BLUE),
            ("M04 前三區　LSQ4 → T4", effects["M_T4_LSQ4"], "pose", BLUE),
            ("M04 前三區　F4 → T4", effects["M_T4_F4"], "pose", BLUE),
        ],
        (-0.4, 4.2),
        [0, 1, 2, 3, 4],
    )
    panel(
        fig,
        "B    固定 10,750 個人框，拆解 M04 訓練前後的差異",
        0.462,
        [
            (f"{bits} 位元　" + txt, swaps[f"qat{bits}"], key, color)
            for bits, color in [(3, TEAL), (4, BLUE)]
            for txt, key in [
                ("只換座標", "xy_first"),
                ("只換關節信心", "conf_first"),
                ("兩者都換", "total"),
            ]
        ],
        (-0.25, 1.5),
        [0, 0.5, 1, 1.5],
    )
    label(
        fig,
        0.047,
        0.064,
        "區間採 1,000 次影像配對重抽，未校正多重比較。LSQ4 指本地尺度擬合。各方法的校準程序有差異。",
        9.4,
        shade=SLATE,
    )
    label(
        fig,
        0.047,
        0.034,
        "下圖以各自訓練前為基準，讀出區固定 8 位元。單獨換座標或信心只用於離線診斷。",
        9.4,
        shade=SLATE,
    )
    fig.savefig(OUT / "paired-effects.svg")
    fig.savefig(OUT / "paired-effects.pdf", backend="cairo")
    fig.savefig(OUT / "paired-effects.png", dpi=168)
    plt.close(fig)


if __name__ == "__main__":
    main()
