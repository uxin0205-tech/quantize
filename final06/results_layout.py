"""Typeset the same tables, contrasts and interpretation in PDF and Markdown."""

from matplotlib.patches import Rectangle

from .thesis_figure import BLUE, INK, SLATE, TEAL, label, plt


def formatted(value):
    if value is None or value == "":
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def rect(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle((x, y), w, h, transform=fig.transFigure, color=color, lw=0, zorder=-1)
    )


class Page:
    def __init__(self, title, subtitle):
        self.md = ["## " + title, subtitle]
        self.fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        self.renderer = self.fig.canvas.get_renderer()
        self.y = 0.858
        label(self.fig, 0.055, 0.928, title, 19, True)
        label(self.fig, 0.055, 0.892, subtitle, 10, False, SLATE)
        rect(self.fig, 0.055, 0.869, 0.89, 0.002, TEAL)

    def limit(self, s, pt, bold=False):
        from .thesis_figure import BOLD, NORMAL

        font = (BOLD if bold else NORMAL).copy()
        font.set_size(pt)
        return (
            self.renderer.get_text_width_height_descent(s, font, ismath=False)[0]
            / self.fig.bbox.width
        )

    def heading(self, title):
        self.md.append("### " + title)
        label(self.fig, 0.055, self.y - 0.018, title, 12.5, True, TEAL)
        self.y -= 0.041

    def lines(self, s, small):
        import re

        self.md.append(s)
        size = 9 if small else 10.2
        line = ""
        for word in re.findall(r"[\x20-\x7E]+|.", s):
            if self.limit(line + word, size) > 0.878 and word not in "，。；、）]。":
                self.put(line, size, small)
                line = ""
            line += word
        self.put(line, size, small)
        self.y -= 0.009

    def put(self, s, size, small):
        label(
            self.fig,
            0.055,
            self.y - 0.010,
            s.strip(),
            size,
            False,
            SLATE if small else INK,
        )
        self.y -= 0.018 if small else 0.021

    def text(self, s):
        self.lines(s, False)

    def note(self, s):
        self.lines(s, True)

    def mdtable(self, head, values):
        def row(v):
            return "| " + " | ".join(map(formatted, v)) + " |"

        self.md.append(
            "\n".join(
                [
                    row(head),
                    row(["---"] + ["---:"] * (len(head) - 1)),
                    *map(row, values),
                ]
            )
        )

    def table(self, header, widths, values, emphasis=None):
        cols = header.split("|")
        self.mdtable(cols, values)
        h = 0.027
        for i, items in enumerate([cols, *values]):
            focus = items[0] == emphasis
            bg = (
                INK
                if i == 0
                else "#D9F1EB"
                if focus
                else "#EFF4F7"
                if i % 2
                else "#F9FBFC"
            )
            rect(self.fig, 0.055, self.y - h, 0.89, h, bg)
            x = 0.055
            for j, (item, w) in enumerate(zip(items, widths, strict=True)):
                span = 0.89 * w / sum(widths)
                v = formatted(item)
                b = i == 0 or focus
                size = 9.2
                while self.limit(v, size, b) > span - 0.008:
                    size -= 0.2
                    if size < 7.4:
                        raise ValueError(("narrow column", cols[j], v))
                color = "white" if i == 0 else TEAL if focus else INK
                label(
                    self.fig, x + span / 2, self.y - h / 2, v, size, b, color, "center"
                )
                x += span
            self.y -= h
        self.y -= 0.012

    def plot(self, legend, items, ticks):
        self.mdtable(
            ["項目", "AP 差", legend],
            [[n, f"{v:+.3f}", f"[{l:+.3f}, {r:+.3f}]"] for n, v, l, r in items],
        )
        h = 0.032
        y = self.y - 0.019
        n = len(items)
        label(self.fig, 0.055, self.y - 0.005, "比較項目", 9, True, SLATE)
        label(
            self.fig,
            0.945,
            self.y - 0.005,
            "AP 差與 " + legend,
            9,
            True,
            SLATE,
            "right",
        )
        ax = self.fig.add_axes([0.356, y - n * h, 0.292, n * h])
        ax.set_xlim(ticks[0] - 0.015, ticks[-1] + 0.015)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(labelsize=8, colors=SLATE, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DCE4E8", lw=0.7)
        ax.axvline(0, color=SLATE, lw=1)
        for i, (name, mid, low, high) in enumerate(items):
            color = TEAL if low > 0 else BLUE
            ax.plot([low, high], [i, i], color=color, lw=1.8, marker="|", markersize=6)
            ax.scatter(
                [mid], [i], s=41, color=color, zorder=4, edgecolor="white", lw=0.7
            )
            pos = y - (i + 0.5) * h
            label(self.fig, 0.055, pos, name, 9.3, False, INK)
            self.fig.text(
                0.945,
                pos,
                f"{mid:+.3f}  [{low:+.3f}, {high:+.3f}]",
                ha="right",
                va="center",
                fontfamily="DejaVu Sans Mono",
                fontsize=9.2,
                color=INK,
            )
        self.y = y - n * h - 0.037

    def finish(
        self,
        path,
        number,
        stamp,
        *,
        section="06    /    YOLO S16   +   MambaPose M04",
        footer="system   6080a77      /      B1     Joint4     COCO val2017",
    ):
        if self.y < 0.05:
            raise ValueError(("page overflow", number, self.y))
        label(
            self.fig,
            0.055,
            0.969,
            section,
            9.2,
            True,
            TEAL,
        )
        label(
            self.fig,
            0.945,
            0.969,
            "整數量化實驗     /     " + f"{number:02d}",
            9.2,
            True,
            SLATE,
            "right",
        )
        rect(self.fig, 0.055, 0.054, 0.89, 0.001, "#CCDCE1")
        label(
            self.fig,
            0.055,
            0.035,
            footer,
            8.5,
            False,
            SLATE,
        )
        label(self.fig, 0.945, 0.035, stamp + "   台北時間", 8.5, False, SLATE, "right")
        self.fig.savefig(path, backend="cairo")
        plt.close(self.fig)
        return "\n\n".join(self.md)
