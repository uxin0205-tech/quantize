"""Original-view S16 sweeps, using one Matplotlib path per method."""

import matplotlib as mpl
from report_layout import AP, DATA, FILES, GROUPS, NAMES, SPECS, csv_name

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

INK = "#21384c"
GRAY = "#587084"
PALETTE = {
    "N": "#1663b2",
    "C": "#008563",
    "LSQ": "#da7000",
    "H": "#7545ac",
    "W": "#b43a55",
    "Tri+": "#273d54",
}
SYMBOLS = dict(zip(SPECS, ("o", "s", "^", "D", "X", "*"), strict=True))
COND = [
    "",
    " (fixed Backbone C6)",
    " (fixed Backbone C6, Neck H5)",
    " (fixed Backbone C6, Neck H5, Person Head C7)",
]
META = "Person: COCO val2017 (5,000)    •    Ball and Bat: BBAT search-val (600)    •    No flip"
STEMS = ["backbone_ap", "ap", "personhead_ap", "bbathead_ap", "ap", "coco_ap"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": "white",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "yolo-coco-bbat-original",
        "pdf.fonttype": 42,
        "path.simplify": False,
        "axes.axisbelow": True,
        "axes.formatter.useoffset": False,
    }
)

# Ascending ranges (low, high, major spacing, fraction at top). Match the
# BBAT reference's ranges. The COCO bands enclose the actual val2017 values.
RANGES = {
    (0, "person"): [
        (50.065, 50.24, 0.05, 0.20),
        (54.45, 55.18, 0.2, 0.33),
        (56.08, 56.61, 0.2, 0.45),
        (56.81, 57.49, 0.05, 1),
    ],
    (0, "ball"): [
        (54.32, 55.69, 0.5, 0.195),
        (61.48, 67.62, 1, 0.425),
        (67.86, 68.94, 0.1, 1),
    ],
    (0, "bat"): [
        (70.08, 71.18, 0.5, 0.195),
        (76.69, 78.08, 0.5, 0.425),
        (79.05, 80.37, 0.1, 1),
    ],
    (1, "person"): [
        (51.12, 52.62, 0.5, 0.2),
        (55.94, 56.48, 0.2, 0.33),
        (56.68, 56.84, 0.05, 0.45),
        (56.85, 57.29, 0.05, 1),
    ],
    (1, "ball"): [
        (62.86, 63.17, 0.1, 0.18),
        (66.88, 67.44, 0.1, 0.37),
        (67.49, 67.67, 0.05, 0.605),
        (67.72, 68.26, 0.05, 1),
    ],
    (1, "bat"): [
        (73.45, 74.68, 0.5, 0.18),
        (78.28, 79.56, 0.2, 0.425),
        (79.63, 80.4, 0.1, 1),
    ],
    (2, "person"): [
        (48.92, 50.64, 0.5, 0.20),
        (55.22, 55.94, 0.2, 0.32),
        (56.06, 56.46, 0.1, 0.50),
        (56.77, 57.73, 0.1, 1),
    ],
    (3, "ball"): [
        (63.36, 63.73, 0.2, 0.163),
        (65.14, 67.08, 0.5, 0.35),
        (67.432, 67.664, 0.02, 0.701),
        (67.784, 68.14, 0.05, 1),
    ],
    (3, "bat"): [
        (72.94, 74.06, 0.5, 0.15),
        (76.58, 78.66, 0.5, 0.294),
        (78.885, 79.079, 0.05, 0.435),
        (79.265, 79.48, 0.05, 0.59),
        (79.593, 79.888, 0.02, 1),
    ],
}


def grid(ax):
    ax.grid(axis="y", color="#d5dce3", lw=0.75, linestyle="--")
    ax.grid(axis="x", color="#e0e6ec", lw=0.7, linestyle=":")
    ax.tick_params(direction="out", pad=5, length=4, colors="#263442")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="y", which="minor", length=2.5, color="#8996a3")
    ax.spines["bottom"].set_color("#263442")


def ticks(lo, hi, d):
    return np.arange(np.ceil(lo / d - 1e-8), np.floor(hi / d + 1e-8) + 1) * d


def segmented(ax, bands, values, tri=None):
    limits, slots, major, minor, labels = [], [], [], [], []
    if tri is not None:
        limits = [tri - 0.6, tri + 0.6]
        slots = [0.0, 0.07]
        major = [tri]
        labels = [f"{tri:.3f}"]
    for lo, hi, step, top in bands:
        limits.extend([lo, hi])
        slots.extend([slots[-1] + 0.021 if slots else 0.0, top])
        marks = ticks(lo, hi, step)
        major.extend(marks)
        labels.extend(f"{m:.2f}".rstrip("0").rstrip(".") for m in marks)
        minor.extend(ticks(lo, hi, step / (5 if step <= 0.1 else 2)))
    assert np.all(np.diff(limits) > 0) and np.all(np.diff(slots) > 0) and slots[-1] == 1
    assert len(set(labels)) == len(labels)
    for v in values:
        assert any(
            lo < v < hi for lo, hi in zip(limits[::2], limits[1::2], strict=True)
        ), v
    ax.set_yscale(
        "function",
        functions=(
            lambda y: np.interp(y, limits, slots),
            lambda y: np.interp(y, slots, limits),
        ),
    )
    ax.set_yticks(major, labels)
    ax.set_yticks(minor, minor=True)
    ax.set_ylim(limits[0], limits[-1])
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
                color="#26364b",
                transform=ax.transAxes,
                clip_on=False,
            )


def page(title, xlabel):
    fig, ax = plt.subplots(figsize=(9, 8.35))
    fig.subplots_adjust(left=0.118, right=0.974, bottom=0.095, top=0.875)
    fig.suptitle(title, fontsize=18 if len(title) < 44 else 16.5, weight="bold", y=0.98)
    grid(ax)
    ax.set_xlabel(xlabel, fontsize=13, labelpad=9)
    ax.set_ylabel("AP (IoU 0.50–0.95)", fontsize=13, labelpad=9)
    return fig, ax


def legend(fig, ax, n):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncols=n,
        frameon=False,
        columnspacing=1.7,
        handlelength=2.5,
        handletextpad=0.55,
        fontsize=12,
    )


def flat(ax, bits, value, label):
    ax.set_ylim(value - 0.04, value + 0.04)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.plot(
        bits,
        [value] * len(bits),
        lw=1.65,
        marker="o",
        ms=5.1,
        mec="white",
        mew=0.6,
        color=PALETTE["N"],
        label=label,
    )


def primary(rows, index, metric):
    key = metric + "_AP"
    values = {(r["method"], r["bits"]): r[key] for r in rows if r["bits"] < 8}
    fig, ax = page(
        metric.title() + " AP" + COND[index], NAMES[index] + " weight precision"
    )
    bits = [7, 6, 5, 4]
    ax.set_xticks([*bits, 3], [f"{b}b" for b in (*bits, 3)])
    ax.set_xlim(7.18, 2.82)
    if len(set(values.values())) == 1:
        flat(ax, [*bits, 3], values["Tri+", 3], "All quantization methods (same AP)")
        legend(fig, ax, 1)
        return fig
    segmented(ax, RANGES[index, metric], values.values(), values["Tri+", 3])
    plotted = {}
    methods = [m for m in SPECS if (m, 7) in values] + ["Tri+"]
    for m in methods:
        tri = m == "Tri+"
        xs = [3] if tri else bits
        (line,) = ax.plot(
            xs,
            [values[m, b] for b in xs],
            color=PALETTE[m],
            marker=SYMBOLS[m],
            ls="none" if tri else "-",
            label="Tri+ (ternary)" if tri else m,
            lw=1.65,
            ms=13 if tri else (5.6 if m in ("W", "LSQ") else 5.1),
            mec=PALETTE[m] if tri else "white",
            mew=1 if tri else 0.6,
            zorder={"N": 4, "C": 3.5, "H": 3}.get(m, 2),
        )
        line.set_gid("series-" + m.replace("+", "plus"))
        plotted.update(
            {
                (m, int(x)): float(y)
                for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
            }
        )
    assert plotted == values
    legend(fig, ax, len(methods))
    return fig


def panels(rows, z=False):
    fig, axes = plt.subplots(1, 2 if z else 3, figsize=(12.8 if z else 14, 6.65))
    fig.subplots_adjust(left=0.067, right=0.982, bottom=0.145, top=0.79, wspace=0.34)
    title = (
        "Ball and Bat AP" + COND[3]
        if z
        else "Neck H5 QAT (fixed Backbone C6, Person Head C7, Ball & Bat Head H6)"
    )
    fig.suptitle(title, y=0.97, fontsize=16.5, weight="bold")
    for ax, metric in zip(axes, AP[1:] if z else AP, strict=True):
        field = metric + "_AP"
        grid(ax)
        ax.set_title(metric.title() + " AP", pad=13, fontsize=13, weight="bold")
        ax.set_ylabel("AP (IoU 0.50–0.95)", fontsize=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=9))
        ax.yaxis.set_minor_locator(AutoMinorLocator(4))
        if z:
            bands = (
                [(65.12, 66.63, 0.5, 0.25), (67.49, 68.29, 0.1, 1)]
                if metric == "ball"
                else [(76.52, 78.48, 0.5, 0.27), (78.82, 79.94, 0.1, 1)]
            )
            segmented(ax, bands, [r[field] for r in rows])
            for method, color, marker in [
                ("C", PALETTE["C"], "s"),
                ("C + Z1FP", PALETTE["N"], "o"),
                ("H", "#7545ac", "D"),
                ("H + Z1FP", "#cf6800", "^"),
            ]:
                series = [r for r in rows if r["method"] == method]
                assert [r["bits"] for r in series] == [7, 6, 5, 4]
                ax.plot(
                    [7, 6, 5, 4],
                    [r[field] for r in series],
                    color=color,
                    marker=marker,
                    lw=1.8,
                    mec="white",
                    mew=0.6,
                    ms=6.8,
                    label=method,
                )
            ax.set_xlim(7.16, 3.84)
            ax.set_xticks([7, 6, 5, 4], ["7b", "6b", "5b", "4b"])
            ax.set_xlabel("Ball & Bat Head weight precision", fontsize=11, labelpad=9)
        else:
            for b, color, marker in [(6, "#1663b2", "o")]:
                series = [r for r in rows if r["bits"] == b]
                means = []
                for x, m in enumerate(["inherited", "PTQ", "reduced"]):
                    data = [v[field] for v in series if v["method"] == m]
                    means.append(np.mean(data))
                    if len(data) > 1:
                        ax.scatter(
                            np.linspace(x - 0.055, x + 0.055, len(data)),
                            data,
                            s=14,
                            color=color,
                            alpha=0.58,
                        )
                ax.plot(
                    range(3),
                    means,
                    color=color,
                    marker=marker,
                    lw=1.75,
                    mec="white",
                    mew=0.65,
                    ms=7,
                    label="PTQ and QAT means (small dots show individual seeds)",
                )
            ax.set_xticks([0, 1, 2], ["QAT\noriginal LR", "PTQ", "QAT\nLR × 1/20"])
            ax.set_xlim(-0.24, 2.24)
            ax.tick_params(axis="x", labelsize=10)
            ax.margins(y=0.14)
    legend(fig, axes[0], 4 if z else 1)
    return fig


def zperson(rows):
    assert len({r["person_AP"] for r in rows}) == 1
    fig, ax = page("Person AP" + COND[3], "Ball & Bat Head weight precision")
    flat(ax, [7, 6, 5, 4], rows[0]["person_AP"], "C and H, with or without Z1FP")
    ax.set_xticks([7, 6, 5, 4], ["7b", "6b", "5b", "4b"])
    ax.set_xlim(7.18, 3.82)
    legend(fig, ax, 1)
    return fig


def intervals(pairs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.976, bottom=0.145, top=0.745, wspace=0.12)
    fig.suptitle("Z1FP AP change" + COND[3], y=0.967, fontsize=16, weight="bold")
    fig.text(
        0.5,
        0.889,
        "BBAT search-val   •   600 images   •   232 source groups   •   no flip",
        ha="center",
        fontsize=11,
        color=GRAY,
    )
    fig.text(
        0.5,
        0.842,
        "Z1FP minus the same model before calibration   •   paired 95% intervals   •   2,000 group resamples",
        ha="center",
        fontsize=10.5,
        color=GRAY,
    )
    for ax, field in zip(axes, ["ball", "bat"], strict=True):
        data = [r for r in pairs if r["metric"] == field + "_AP"]
        assert len(data) == 8
        pos = np.arange(8)
        ax.axvline(0, color="#63798a", ls=(0, (4, 3)), lw=1.3)
        for y, r in enumerate(data):
            color = PALETTE[r["parent"][0]]
            ax.plot(
                [r["low_95"], r["high_95"]], [y, y], c=color, lw=1.9, marker="|", ms=8
            )
            ax.plot(
                r["delta_AP"], y, marker="o", ms=7.4, mec="white", mew=0.75, color=color
            )
        ax.set_title(field.title() + " AP", fontsize=13, weight="bold", pad=12)
        ax.set_yticks(pos, [r["parent"] for r in data])
        ax.set_ylim(7.65, -0.65)
        ax.set_xlabel("AP change (points)", labelpad=8)
        lo, hi = ax.get_xlim()
        marks = MaxNLocator(nbins=7).tick_values(lo, hi)
        ax.set_xticks(marks[(marks >= lo) & (marks <= hi)])
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.grid(axis="x", lw=0.75, color="#d5dce3", ls="--")
        ax.grid(axis="y", lw=0.65, color="#e0e6ec", ls=":")
    return fig


def chart_list(i, rows, pairs):
    if i < 4:
        for metric in AP:
            stem = ("neck_" if i == 1 else "") + metric + "_ap"
            yield stem, primary(rows, i, metric)
    elif i == 4:
        yield "person", zperson(rows)
        yield "original", panels(rows, z=True)
        yield "intervals", intervals(pairs)
    else:
        yield "coco_ap", panels(rows)


def check_layout(fig):
    fig.canvas.draw()
    canvas = fig.bbox
    for ax in fig.axes:
        ticks = ax.get_yticklabels()
        bounds = sorted(
            [t.get_window_extent() for t in ticks if t.get_visible()],
            key=lambda a: a.y0,
        )
        assert all(a.y1 < b.y0 for a, b in zip(bounds, bounds[1:])), (
            fig._suptitle.get_text(),
            [t.get_text() for t in ticks],
        )
        for t in ticks + ax.get_xticklabels() + [ax.xaxis.label, ax.yaxis.label]:
            if t.get_text() and t.get_visible():
                bb = t.get_window_extent()
                assert (
                    bb.x0 >= 0
                    and bb.x1 <= canvas.width
                    and bb.y0 >= 0
                    and bb.y1 <= canvas.height
                ), (t, bb)
    for t in [*fig.texts, *fig.legends]:
        bb = t.get_window_extent()
        assert (
            bb.x0 >= 0
            and bb.x1 <= canvas.width
            and bb.y0 >= 0
            and bb.y1 <= canvas.height
        ), (t, bb)
    if fig.legends:
        assert fig.legends[0].get_window_extent().y0 > max(
            ax.bbox.y1 for ax in fig.axes
        )


def draw(groups, pairs, output):
    import importlib.util
    from zipfile import ZIP_DEFLATED, ZipFile

    from matplotlib.backends.backend_pdf import PdfPages

    with (
        PdfPages(output / "yolo_coco/figures.pdf") as book,
        ZipFile(output / "yolo_figures.zip", "w", compression=ZIP_DEFLATED) as package,
    ):
        for i, g in enumerate(GROUPS):
            if g not in groups:
                continue
            root = output / FILES[i]
            path = root / "figures"
            path.mkdir(parents=True, exist_ok=True)
            with PdfPages(root / (STEMS[i] + ".pdf")) as section:
                for name, fig in chart_list(i, groups[g], pairs):
                    check_layout(fig)
                    dataset = (
                        "COCO val2017 (5,000 images)"
                        if "person" in name
                        else "BBAT search-val (600 images)"
                    )
                    desc = META if i == 5 else dataset + "  |  no flip"
                    fig.savefig(
                        path / (name + ".png"),
                        dpi=180 if i < 4 or name == "person" else 225,
                        metadata={"Description": desc},
                    )
                    fig.savefig(
                        path / (name + ".svg"),
                        metadata={"Date": None, "Description": desc},
                    )
                    for ext in (".png", ".svg"):
                        f = path / (name + ext)
                        package.write(f, str(f.relative_to(output)))
                    section.savefig(fig)
                    book.savefig(fig)
                    plt.close(fig)
                    print(g, name, flush=True)
        # Include the dedicated QAT validation, resampling and training panels
        # without mixing their BBAT formal-val data into the search-val sweep.
        if "qat" in groups:
            root = output / "yolo_qat"
            spec = importlib.util.spec_from_file_location(
                "qat_figures", DATA / "yolo_qat/code/charts.py"
            )
            with mpl.rc_context(), PdfPages(root / "ap.pdf") as extra:
                qa = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(qa)
                qa.FIGS = root / "figures"
                for name, fig in qa.panel_list():
                    book.savefig(fig)
                    qa.save(fig, name, extra)
                    for ext in (".png", ".svg"):
                        f = qa.FIGS / (name + ext)
                        package.write(f, str(f.relative_to(output)))


def redraw(source=DATA, output=DATA):
    """Regenerate the 20 chart pairs, PDFs and ZIP from the report CSVs only."""
    import csv

    def read_rows(path):
        with path.open(encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    groups = {}
    for g, folder in zip(GROUPS, FILES, strict=True):
        rows = read_rows(source / folder / csv_name(g))
        for r in rows:
            assert (
                r["person_dataset"] == "COCO val2017" and r["person_images"] == "5000"
            )
            assert (
                r["ball_bat_dataset"] == "BBAT search-val"
                and r["ball_bat_images"] == "600"
            )
            assert r["flip"] == "False"
            r["bits"] = int(r["bits"])
            for key in AP:
                r[key + "_AP"] = float(r[key + "_AP"])
        groups[g] = rows
    assert list(map(len, groups.values())) == [18, 22, 22, 22, 16, 7]
    pairs = read_rows(source / "yolo_coco/z1fp_intervals.csv")
    for r in pairs:
        assert r["images"] == "600" and r["groups"] == "232"
        for k in ("low_95", "high_95", "delta_AP"):
            r[k] = float(r[k])
    (output / "yolo_coco").mkdir(parents=True, exist_ok=True)
    draw(groups, pairs, output)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA,
        help="Root for rendered figures (default: uxin_data)",
    )
    redraw(output=parser.parse_args().output)
