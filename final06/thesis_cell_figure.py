"""Draw the two complementary 3-bit coordinate comparisons from scored data."""

import csv

from .protocol import read
from .thesis_cells import DEST
from .thesis_figure import BLUE, INK, SLATE, TEAL, label, plt

ROOT = DEST / "matched"


def main():
    with (DEST / "effects.csv").open(encoding="utf-8-sig") as f:
        whole = next(r for r in csv.DictReader(f) if r["setting"] == "qat3")
    with (ROOT / "effects.csv").open(encoding="utf-8-sig") as f:
        seeds = list(csv.DictReader(f))
    matched = read(ROOT / "summary.json")
    fig = plt.figure(figsize=(10.5, 8.4), facecolor="white")
    label(fig, 0.058, 0.94, "3 位元訓練後，哪些關節的座標改善最多？", 19, True)
    label(
        fig,
        0.058,
        0.891,
        "固定 YOLO 的 10,750 個人框與訓練前的關節信心，每次只替換指定關節的座標。",
        11,
        shade=SLATE,
    )
    label(fig, 0.058, 0.816, "A    全部關節與等量配對的比較", 13, True)
    label(fig, 0.94, 0.816, "串接 Pose AP", 10, True, SLATE, "right")
    ax = fig.add_axes([0.331, 0.535, 0.58, 0.245])
    ref = matched["baseline"]
    ax.axvline(ref, lw=1, color=SLATE, ls="dashed")
    ax.set_xlim(68.055, 68.89)
    ax.set_ylim(3.8, -0.8)
    ax.set_xticks([68.1, 68.3, 68.5, 68.7, 68.9])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9, colors=SLATE, length=0, pad=5)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e4e9ed")
    series = [
        ("改選格", int(whole["changed"]), float(whole["only_switch_AP"]), TEAL),
        (
            "同格",
            int(whole["total"]) - int(whole["changed"]),
            float(whole["only_stay_AP"]),
            BLUE,
        ),
        ("配對後的改選格", matched["n"], matched["mean_switch_AP"], TEAL),
        ("配對後的同格", matched["n"], matched["mean_stay_AP"], BLUE),
    ]
    for i, (name, n, ap, c) in enumerate(series):
        y = i * 0.83 + (0.53 if i >= 2 else 0)
        pos = 0.535 + 0.245 * (3.8 - y) / 4.6
        label(fig, 0.058, pos, name, 10.5, True, c)
        label(fig, 0.292, pos, f"{n:,} 個", 10, False, SLATE, "right")
        ax.plot([ref, ap], [y, y], color=c, lw=2.0)
        ax.scatter([ap], [y], s=62, zorder=4, c=c, edgecolors="white")
        ax.text(
            ap + 0.022, y, f"{ap:.3f}", va="center", fontsize=10, weight="bold", color=c
        )
    ax.axhline(1.5, color="#e5ebed", lw=0.8)
    label(
        fig,
        0.058,
        0.463,
        f"虛線標示訓練前的 AP {ref:.3f}。配對組依關節部位、人框面積、人框信心及關節信心分層，取五次平均。",
        10,
        shade=SLATE,
    )
    label(fig, 0.058, 0.388, "B    只替換改選格組，與只替換同格組相比", 13, True)
    label(fig, 0.94, 0.388, "AP 差與 95% 區間", 10, True, SLATE, "right")
    results = [
        ("全部關節", *[float(whole["difference" + x]) for x in ("", "_lo", "_hi")]),
        (
            "等量配對",
            *[
                matched["mean_switch_minus_stay"]["delta" + x]
                for x in ("", "_lo", "_hi")
            ],
        ),
    ]
    ax = fig.add_axes([0.217, 0.214, 0.453, 0.14])
    ax.axvline(0, color=SLATE, lw=1)
    ax.set_xlim(-0.75, 0.65)
    ax.set_ylim(1.5, -0.5)
    ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9, colors=SLATE, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e4e9ed")
    for i, (txt, delta, lo, hi) in enumerate(results):
        c = [BLUE, TEAL][i]
        ax.plot([lo, hi], [i, i], marker="|", color=c, lw=2)
        ax.scatter([delta], [i], color=c, s=57, edgecolors="white", zorder=4)
        pos = 0.214 + 0.14 * (1.5 - i) / 2
        label(fig, 0.058, pos, txt, 10.5, True, INK)
        fig.text(
            0.94,
            pos,
            f"{delta:+.3f}  [{lo:+.3f}, {hi:+.3f}]",
            ha="right",
            va="center",
            color=INK,
            fontfamily="DejaVu Sans Mono",
            fontsize=10,
        )
    label(
        fig,
        0.058,
        0.124,
        "正值代表改選格組較高。區間依 COCO val2017 的 5,000 張影像逐圖配對重抽 1,000 次。",
        9.8,
        shade=SLATE,
    )
    lo, hi = (
        min(float(r["delta"]) for r in seeds),
        max(float(r["delta"]) for r in seeds),
    )
    label(
        fig,
        0.058,
        0.083,
        f"五次配對的 AP 差介於 {lo:+.3f} 和 {hi:+.3f}，共用一組訓練權重。分組依據是兩次預測選到的格子是否相同。",
        9.8,
        shade=SLATE,
    )
    label(
        fig,
        0.058,
        0.044,
        "這是探索性分析。保留原模型的選格結果並交叉使用輸出座標，無法證明改寫選格會帶來相同效果。",
        9.8,
        shade=SLATE,
    )
    fig.savefig(DEST / "coordinates.pdf", backend="cairo")
    fig.savefig(DEST / "coordinates.svg")
    fig.savefig(DEST / "coordinates.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
