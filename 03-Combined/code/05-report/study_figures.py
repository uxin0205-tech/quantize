"""Figures for the research folio. Crop the same plotted region for the standalone assets."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.transforms import Bbox

from .results_layout import Page, rect
from .thesis_figure import BLUE, INK, SLATE, TEAL, label

AMBER = "#A65024"
PALE = "#E1EAF0"
mpl.rcParams["svg.hashsalt"] = "quantize06"
mpl.rcParams["axes.unicode_minus"] = False


class StudyPage(Page):
    def __init__(self, folder, title, subtitle):
        super().__init__(title, subtitle)
        self.folder = Path(folder)
        self.title = title
        self.caption = ""

    def task_gaps(self, methods):
        top = self.y
        title = "同為 4 位元，改用其他方法相對 T4 的分差"
        label(self.fig, 0.055, top - 0.008, title, 10.5, True)
        label(
            self.fig,
            0.944,
            top - 0.008,
            "正值較高　／　負值較低",
            8.4,
            False,
            SLATE,
            "right",
        )
        x = 0.18
        w = 0.765 / 5
        for i, h in enumerate(["人框 AP", "球 AP", "球棒 AP", "MLB 球 F1", "Pose AP"]):
            label(self.fig, x + w * (i + 0.5), top - 0.044, h, 9, True, SLATE, "center")
        by_id = {r[0]: r for r in methods}
        for row, key in enumerate(
            ["L4", "H4", "F4", "N4", "J4", "W4", "LSQ4", "SD4", "LSSD4"]
        ):
            y = top - 0.077 - 0.031 * row
            label(self.fig, 0.056, y, key, 9.2, True)
            for i in range(5):
                diff = by_id[key][1 + i] - by_id["T4"][1 + i]
                color = (
                    "#BDE7DF"
                    if diff > 0
                    else "#EAF1F6"
                    if diff > -0.5
                    else "#FAE3CE"
                    if diff > -2
                    else "#853F28"
                )
                rect(self.fig, x + i * w, y - 0.014, w - 0.003, 0.028, color)
                label(
                    self.fig,
                    x + w * (i + 0.5),
                    y,
                    f"{diff:+.3f}",
                    8.9,
                    False,
                    INK if diff > -2 else "white",
                    "center",
                )
        self.y = top - 0.347
        self.graph("task-gaps", top, title)

    def joint_offsets(self, data):
        top = self.y
        title = "同格座標偏移與人工標註命中率的損失"
        label(self.fig, 0.055, top - 0.008, title, 10.5, True)
        for x, caption, idx, max_x, ticks in [
            (0.114, "平均偏移（裁切像素）", 3, 2.45, [0, 0.5, 1, 1.5, 2]),
            (0.575, "W8 減向量組 PCK（百分點）", 7, 1.48, [0, 0.3, 0.6, 0.9, 1.2]),
        ]:
            label(self.fig, x, top - 0.045, caption, 9, True, SLATE)
            ax = self.fig.add_axes([x, top - 0.31, 0.37, 0.246])
            ax.set_xlim(0, max_x)
            ax.set_ylim(len(data) - 0.5, -0.5)
            ax.set_yticks([])
            ax.set_xticks(ticks)
            ax.tick_params(labelsize=8, colors=SLATE, length=0, pad=4)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", color=PALE, lw=0.8, zorder=0)
            values = [v[idx] if idx == 3 else -v[idx] for v in data]
            for j, (v, n) in enumerate(zip(data, values, strict=True)):
                c = AMBER if n == max(values) else TEAL if idx == 3 else BLUE
                ax.barh(j, n, height=0.51, color=c, zorder=3)
                ax.text(
                    n + 0.018 * max_x, j, f"{n:.2f}", va="center", fontsize=8.3, color=c
                )
                label(
                    self.fig,
                    x - 0.016,
                    top - 0.064 - 0.246 * (j + 0.5) / len(data),
                    v[1],
                    9,
                    True,
                    INK,
                    "right",
                )
        self.y = top - 0.347
        self.graph("joint-offsets", top, title)

    def frontier(self, data):
        top = self.y
        title = "每個檔案容量上限內，可達到的最高串接 Pose AP"
        label(self.fig, 0.055, top - 0.009, title, 10.4, True)
        ax = self.fig.add_axes([0.14, top - 0.262, 0.784, 0.19])
        xs = [r[2] for r in data]
        ys = [r[3] for r in data]
        ax.set_xlim(16, 29)
        ax.set_ylim(69.06, 71.02)
        ax.set_xticks([16, 18, 20, 22, 24, 26, 28])
        ax.set_yticks([69.2, 69.6, 70, 70.4, 70.8])
        ax.tick_params(labelsize=8.3, colors=SLATE, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(color=PALE, lw=0.8)
        ax.axhline(70.94125, ls="--", lw=1, color=AMBER)
        ax.text(16.2, 70.89, "70.941", color=AMBER, fontsize=8, va="top")
        ax.step([*xs, 29], [*ys, ys[-1]], where="post", lw=1.7, color=TEAL)
        ax.scatter(
            xs,
            ys,
            s=24,
            color=[TEAL if v[6] is not None else AMBER for v in data],
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
        for i in [0, 3, 11, 16, 18]:
            ax.annotate(
                f"{ys[i]:.3f}",
                (xs[i], ys[i]),
                xytext=(5, -12),
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
        label(
            self.fig,
            0.055,
            top - 0.04,
            "縱軸為 Pose AP，橫軸為兩份 QMS 合計 MB。橘點缺少同設定的球類成績。",
            8.9,
            False,
            SLATE,
        )
        self.y = top - 0.302
        self.graph("budget-frontier", top, title)

    def graph(self, stem, top, caption):
        bounds = Bbox.from_extents(
            0.045, self.y + 0.002, 0.955, top + 0.009
        ).transformed(self.fig.transFigure - self.fig.dpi_scale_trans)
        for ext in ("svg", "png"):
            self.fig.savefig(
                self.folder / (stem + "." + ext),
                dpi=240,
                bbox_inches=bounds,
                facecolor="white",
                metadata={"Date": None} if ext == "svg" else None,
            )
        self.md.append(f"![{caption}]({stem}.png)")
        self.y -= 0.009

    def forest(self, stem, title, items, ticks, level="95% 區間"):
        t = self.y
        label(self.fig, 0.055, t - 0.007, title, 10.3, True, INK)
        self.y -= 0.033
        self.plot(level, items, ticks)
        self.graph(stem, t, title)

    def methods(self, items):
        top = self.y
        title = "同一個 M04 搭配不同 YOLO 融合區的串接 Pose AP"
        label(self.fig, 0.055, top - 0.008, title, 10, True)
        ax = self.fig.add_axes([0.081, top - 0.184, 0.829, 0.143])
        ax.set_xlim(-0.55, len(items) - 0.45)
        ax.set_ylim(61.4, 72)
        ax.set_xticks(range(len(items)), [r[0] for r in items])
        ax.set_yticks([62, 65, 68, 71])
        ax.tick_params(labelsize=8, colors=SLATE, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=PALE, lw=0.8)
        for i, v in enumerate(items):
            a = v[5]
            c = TEAL if v[0] == "T4" else SLATE if i < 4 else BLUE
            ax.vlines(i, 61.4, a, color=c, alpha=0.38, lw=2)
            ax.scatter(i, a, s=42, color=c, edgecolor="white", zorder=3)
            ax.text(
                i, a + 0.43, f"{a:.2f}", ha="center", va="bottom", fontsize=8.1, color=c
            )
        self.y = top - 0.216
        self.graph("fusion", top, title)

    def heat(self, matrix):
        top = self.y
        title = "固定其餘兩區為 T4，替換單區後的開發 AP 變化"
        label(self.fig, 0.055, top - 0.007, title, 10, True)
        label(
            self.fig, 0.942, top - 0.007, "相對 T4 的分差", 8.6, False, SLATE, "right"
        )
        cols = ["W4", "LSQ4", "SD4", "LSSD4", "F4", "M4"]
        self.mdtable(
            ["區域", *cols], [[k, *[v.get(x) for x in cols]] for k, v in matrix.items()]
        )
        x = 0.224
        w = 0.72 / len(cols)
        for i, k in enumerate(cols):
            label(self.fig, x + (i + 0.5) * w, top - 0.036, k, 9, True, SLATE, "center")
        for row, (name, items) in enumerate(matrix.items()):
            y = top - 0.067 - 0.04 * row
            label(self.fig, 0.055, y, name, 9.2, True)
            for j, k in enumerate(cols):
                v = items.get(k)
                bg = (
                    "#EDF3F6"
                    if v is None
                    else "#C6ECE1"
                    if v >= 0
                    else "#FAEBDA"
                    if v > -0.75
                    else "#F6D2AD"
                    if v > -2
                    else "#ECB28F"
                    if v > -5
                    else "#943C27"
                )
                fg = "white" if v is not None and v <= -5 else INK
                rect(self.fig, x + w * j, y - 0.019, w - 0.003, 0.038, bg)
                label(
                    self.fig,
                    x + w * (j + 0.5),
                    y,
                    "—" if v is None else f"{v:+.3f}",
                    9.2,
                    False,
                    fg,
                    "center",
                )
        self.y = top - 0.176
        self.graph("sensitivity", top, title)

    def scatter(self, runs):
        top = self.y
        title = "容量與串接 Pose AP 的取捨"
        label(self.fig, 0.055, top - 0.006, title, 10.2, True)
        chosen = {
            "w8-w6467": ("A", 0, -13),
            "balanced-w6467": ("B", 3, 7),
            "compact-w6467": ("C", -5, 8),
            "ygate-mvector": ("D", -2, 8),
            "compact-qa_x": ("E", 5, 6),
            "yfour-mchoice": ("F", -1, 6),
            "w8-w8": ("W8", -4, 7),
        }
        for i, (x, w, lo, hi, yt) in enumerate(
            [
                (0.106, 0.238, 56, 72, [56, 60, 64, 68, 72]),
                (0.426, 0.504, 68.93, 71.17, [69, 69.5, 70, 70.5, 71]),
            ]
        ):
            ax = self.fig.add_axes([x, top - 0.248, w, 0.187])
            label(
                self.fig,
                x,
                top - 0.039,
                "全部 68 組" if i == 0 else "放大 AP 69 附近至原版",
                9,
                True,
                SLATE,
            )
            ax.set_xlim(15, 32.5)
            ax.set_ylim(lo, hi)
            ax.set_xticks([16, 20, 24, 28, 32] if i else [16, 24, 32])
            ax.set_yticks(yt)
            ax.tick_params(labelsize=8, colors=SLATE, length=0, pad=4)
            ax.spines[:].set_visible(False)
            ax.grid(color=PALE, lw=0.7, zorder=1)
            ax.axhline(runs["reference"]["AP"], color=AMBER, lw=1, ls="--")
            if i:
                ax.text(15.35, 70.981, "70.941", color=AMBER, fontsize=8.1, va="bottom")
            for k, r in runs.items():
                if k == "reference":
                    continue
                a, b = r["mb"], r["AP"]
                special = k in chosen
                ax.scatter(
                    a,
                    b,
                    s=34 if special else 14,
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=5 if special else 3,
                    color=TEAL if special else "#93A9C2",
                )
                if special and i:
                    txt, dx, dy = chosen[k]
                    ax.annotate(
                        txt,
                        (a, b),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        ha="center",
                        weight="bold",
                        color=TEAL,
                        fontsize=8.6,
                    )
        label(
            self.fig,
            0.055,
            top - 0.287,
            "橫軸為兩個 QMS 檔案合計 MB，縱軸為 Pose AP。虛線代表原版。相近結果會重疊。",
            8.7,
            False,
            SLATE,
        )
        label(
            self.fig,
            0.055,
            top - 0.307,
            "A 最高 AP　　B 平衡版　　C 精簡版　　D 19 MB 內最高 AP　　E 3 位元 qa_x　　F 最小檔案",
            8.7,
            True,
            TEAL,
        )
        self.y = top - 0.322
        self.graph("size-ap", top, title)
