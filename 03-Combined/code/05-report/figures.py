"""Build the three GitHub figures from the published CSVs, entirely on CPU."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[3]
Y, M, C = [BASE / s for s in ("01-YOLO", "02-MambaPose", "03-Combined")]
navy, green, gray, orange, line = "#143450", "#007b69", "#50697a", "#ba551c", "#d9e4e8"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Noto Sans CJK TC",
            "Noto Sans CJK JP",
            "Microsoft JhengHei",
            "DejaVu Sans",
        ],
        "font.size": 12,
        "text.color": navy,
        "axes.labelcolor": gray,
        "xtick.color": gray,
        "ytick.color": navy,
        "axes.unicode_minus": False,
    }
)


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def base(number, title, note):
    f = plt.figure(figsize=(13.2, 7.0))
    f.text(0.048, 0.925, number, fontsize=13, color=green, weight="bold")
    f.text(0.048, 0.843, title, fontsize=23, weight="bold")
    f.text(0.048, 0.787, note, color=gray, fontsize=11.5)
    return f


def grid(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=line, lw=0.85)


def finish(fig, folder, label):
    fig.savefig(folder / "figures" / label, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def model(folder, label, title, subtitle, data, key):
    fig = base(label, title, subtitle)
    rows = sorted(read(folder / "history" / data), key=lambda x: -float(x["Pose AP"]))
    vals = [float(r["Pose AP"]) for r in rows]
    ax = fig.add_axes([0.12, 0.175, 0.37, 0.52])
    grid(ax)
    ax.set_title(
        "10 種 4 位元方法　／　串接 Pose AP",
        fontsize=13,
        loc="left",
        pad=18,
        weight="bold",
    )
    left = int(min(vals)) - 1
    ax.set_xlim(left, 71.5)
    ax.set_ylim(9.6, -0.7)
    ax.set_xticks(range(left + 1, 72, 2 if left > 60 else 3))
    ax.set_yticks(range(10), [r[key] for r in rows])
    for i, val in enumerate(vals):
        color = green if i == 0 else ("#3f6589" if i < 6 else "#8fa8b6")
        ax.plot([left, val], [i, i], lw=3.5, c=color, alpha=0.40)
        ax.scatter(val, i, s=69, c=color, zorder=5)
        ax.text(
            1.025,
            i,
            f"{val:.3f}",
            ha="left",
            va="center",
            fontsize=11,
            color=color if i < 1 else navy,
            weight="bold" if i == 0 else "normal",
            transform=ax.get_yaxis_transform(),
        )
    effect = read(folder / "data/paired.csv")
    many = len(effect) > 4
    ax = fig.add_axes(
        [0.651, 0.202, 0.29, 0.481] if many else [0.656, 0.225, 0.274, 0.389]
    )
    grid(ax)
    h = max(0.21, max(abs(float(r[k])) for r in effect for k in ("lo", "hi")) * 1.15)
    ax.set_xlim(-h, h)
    ax.set_ylim(len(effect) - 0.65, -0.75)
    ax.set_yticks([])
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.axvline(0, c=navy, lw=1, ls="--")
    ax.set_title(
        "QAT　／　相對對照的 AP 差",
        fontsize=13,
        loc="left",
        pad=16 if many else 48,
        weight="bold",
    )
    for i, r in enumerate(effect):
        lo, v, hi = [float(r[k]) for k in ("lo", "delta", "hi")]
        ax.plot([lo, hi], [i, i], c=green, lw=2.6, marker="|", ms=11)
        ax.scatter(v, i, s=46 if many else 87, c=green, zorder=3)
        ax.text(
            0,
            i - (0.45 if many else 0.3),
            r["comparison"],
            transform=ax.get_yaxis_transform(),
            fontsize=10 if many else 11.5,
            weight="bold",
            va="center",
        )
        ax.text(
            1,
            i - (0.45 if many else 0.3),
            f"{v:+.3f}",
            ha="right",
            transform=ax.get_yaxis_transform(),
            fontsize=10.5 if many else 12,
            va="center",
            color=green,
            weight="bold",
        )
    fig.text(
        0.656,
        0.125,
        "虛線為零。區間跨零，差異方向仍不確定。",
        fontsize=10.5,
        color=gray,
    )
    fig.text(
        0.048,
        0.047,
        f"COCO val2017   /   5,000 張    ·    右圖為 3 種子平均與 {effect[0]['coverage']}% 配對區間，影像重抽 10,000 次。左右兩圖使用不同實驗設定。",
        fontsize=10.5,
        color=gray,
    )
    finish(fig, folder, "methods.png")


def joint():
    f = base(
        "03    /    YOLO  +  MambaPose",
        "平衡版以 22.813 MB 達到 70.663 Pose AP",
        "原始系統 70.941 AP。平衡版比雙 W8 少 26.74% 權重空間，與原始系統相差 0.278 AP。",
    )
    rows = read(C / "data/system-baseball.csv")
    points = {
        r["組合 ID"]: (float(r["QMS MB"]), float(r["Pose AP"]))
        for r in rows
        if r["QMS MB"]
    }
    assert len(points) == 68
    ax = f.add_axes([0.087, 0.2, 0.40, 0.46])
    grid(ax)
    ax.grid(axis="y", color=line, lw=0.85)
    ax.scatter(*zip(*points.values()), s=34, c="#8aa4b7", alpha=0.8)
    ax.set_xlabel("兩份 QMS 權重合計（MB）", labelpad=9)
    ax.set_title(
        "68 組整數串接　／　Pose AP", weight="bold", fontsize=14, loc="left", pad=20
    )
    ax.set_xlim(15, 32.5)
    ax.set_ylim(56.6, 72)
    ax.axhline(70.941, lw=1, c=gray, ls="--")
    names = [
        ("w8-w8", "雙 W8", navy),
        ("w8-w6467", "整數最高", orange),
        ("balanced-w6467", "平衡版", green),
        ("compact-w6467", "精簡版", "#3c79ae"),
    ]
    f.text(0.55, 0.708, "相同人框門檻 0.25　／　B1、Joint4", fontsize=14, weight="bold")
    for x, s in ((0.55, "模型"), (0.812, "權重 MB"), (0.942, "Pose AP")):
        f.text(
            x, 0.625, s, fontsize=11.5, color=gray, ha="left" if x == 0.55 else "right"
        )
    for i, (key, name, color) in enumerate(names):
        x, y = points[key]
        yy = 0.549 - i * 0.078
        ax.scatter(x, y, s=112, zorder=4, color=color, edgecolor="white", linewidth=1)
        f.text(0.55, yy, "●  " + name, color=color, fontsize=13, weight="bold")
        f.text(0.812, yy, f"{x:.3f}", fontsize=13, ha="right")
        f.text(0.942, yy, f"{y:.3f}", fontsize=13, ha="right")
    f.text(0.55, 0.204, "縮小權重後的影片速度", fontsize=12, color=green, weight="bold")
    f.text(
        0.55,
        0.146,
        "雙 W8  3.306 FPS     →     平衡版  2.165 FPS",
        fontsize=13,
        weight="bold",
    )
    f.text(
        0.048,
        0.046,
        "虛線為原始系統。影片資料來自 RTX 5090 的 3 輪空卡測量，每輪扣除前 30 幀後計算 264 幀。",
        fontsize=10.5,
        color=gray,
    )
    finish(f, C, "comparison.png")


if __name__ == "__main__":
    model(
        Y,
        "01    /    YOLO  S16",
        "融合區以 T4 領先，人框加權的增益不穩定",
        "左圖固定 MambaPose 6/4/6/7，只改 YOLO 融合區。右圖固定 YOLO 6/4/6/6，比較人框訓練方式。",
        "fusion.csv",
        "融合區",
    )
    model(
        M,
        "02    /    MambaPose  M04",
        "前三區同為 4 位元，F4 與 T4 的姿態 AP 接近",
        "左圖固定精簡版 YOLO 與 W8 讀出。右圖改用 3/3/3/8，與同一種子的向量監督比較。",
        "methods.csv",
        "前三區",
    )
    joint()
