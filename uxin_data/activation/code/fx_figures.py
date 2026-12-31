"""Matplotlib charts for the SS2D and post-activation experiment. Numbers stay in CSV."""

import act_plan as p
import activation_plots as style
import fx_records as r
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MultipleLocator

FOLDER = r.OUT / "figures"
MAIN = (
    ("base", "Uniform"),
    ("ssio", "SS2D I/O"),
    ("act", "Activation outputs"),
    ("both", "Both"),
)
NAMES = {
    "base": "Uniform",
    "ssin": "SS2D input",
    "ssout": "SS2D output",
    "ssio": "SS2D input and output",
    "act": "Activation outputs",
    "scanact": "SiLU inside SS2D",
    "otheract": "Other activations",
    "both": "I/O + activations",
    "matrix": "All inter-layer features",
    "inner": "Other SS2D features",
    "ssall": "Full SS2D block",
    "resid": "Residual sums",
    "pre": "Before activation",
}


def interval_plot():
    cats = ("ssin", "ssout", "scanact", "otheract", "act", "both", "matrix")
    fig, ax = plt.subplots(figsize=(9, 5.72))
    fig.subplots_adjust(left=0.29, right=0.963, top=0.815, bottom=0.15)
    fig.suptitle(
        "Pose AP change at A7 (fixed YOLO crops)",
        y=0.965,
        fontsize=16.5,
        fontweight="semibold",
    )
    fig.text(
        0.5,
        0.874,
        "Selected MambaPose features kept at INT32   •   Paired 95% intervals",
        ha="center",
        fontsize=10.8,
        color=style.GRAY,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce4ea", lw=0.74)
    ax.axvline(0, color="#506070", lw=1.2)
    for i, tag in enumerate(cats):
        q = r.diff(r.case(7, tag), r.case(7))
        color = (
            style.GRAY
            if tag == "matrix"
            else (style.BLUE if i < 2 else style.GREEN if i < 5 else style.ORANGE)
        )
        low, high = q["low_95"], q["high_95"]
        ax.hlines(i, low, high, lw=2, color=color)
        if low != high:
            ax.vlines([low, high], i - 0.097, i + 0.097, color=color, lw=1.4)
        ax.scatter(
            q["delta"], i, s=62, c=color, edgecolors="white", linewidths=0.8, zorder=5
        )
    ax.set_yticks(range(len(cats)), [NAMES[c] for c in cats])
    ax.set_ylim(len(cats) - 0.5, -0.5)
    ax.set_xlim(-0.38, 1.47)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xlabel("Pose AP difference from uniform A7 (points)", labelpad=10)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12)
    return fig


def regional():
    rows = {
        (int(z["bits"]), z["region"]): z for z in p.rows(r.OUT / "region_effects.csv")
    }
    fig, ax = plt.subplots(figsize=(9, 5.72))
    fig.subplots_adjust(left=0.205, right=0.945, top=0.748, bottom=0.15)
    fig.suptitle(
        "Pose AP recovered by region (fixed YOLO crops)",
        y=0.965,
        fontsize=16.5,
        fontweight="semibold",
    )
    fig.text(
        0.5,
        0.875,
        "Average across 24 restoration orders   •   Paired 95% intervals",
        ha="center",
        fontsize=10.8,
        color=style.GRAY,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce4ea", lw=0.74)
    ax.axvline(0, color="#506070", lw=1.2)
    for b, offset, c, marker in [
        (7, -0.14, style.BLUE, "o"),
        (6, 0.14, style.ORANGE, "s"),
    ]:
        for i, name in enumerate(p.levels("m04")):
            q = rows[b, name]
            value, lo, hi = [float(q[k]) for k in ("average_AP", "low_95", "high_95")]
            y = i + offset
            ax.hlines(y, lo, hi, lw=2, color=c)
            ax.vlines([lo, hi], y - 0.047, y + 0.047, color=c, lw=1.3)
            ax.scatter(
                value,
                y,
                s=59,
                c=c,
                marker=marker,
                edgecolors="white",
                linewidths=0.8,
                label=f"A{b}" if i == 0 else None,
                zorder=4,
            )
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.854), ncols=2, frameon=False)
    ax.set_yticks(range(4), ["Backbone", "SS2D", "Transformer", "Readout"])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(-0.12, 1.4)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xlabel("Mean change from restoring INT32 features (AP points)", labelpad=10)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12)
    return fig


def save(pdf, name, fig):
    fig.savefig(FOLDER / f"{name}.png", dpi=200)
    fig.savefig(FOLDER / f"{name}.svg", metadata={"Date": None})
    pdf.savefig(fig)
    plt.close(fig)


def curves():
    # Preserve every data point, splitting only intervals with no observations.
    ranges = {
        "AP": [
            (41.15, 42.28, 0.4, 24),
            (62.72, 63.13, 0.2, 20),
            (67.88, 68.30, 0.2, 20),
            (69.39, 70.44, 0.2, 36),
        ],
        "AP50": [
            (71.302, 71.39, 0.05, 18),
            (84.61, 85.76, 0.5, 25),
            (87.66, 87.845, 0.05, 34),
            (88.61, 88.68, 0.02, 23),
        ],
        "AP75": [
            (43.72, 45.19, 0.5, 24),
            (70.85, 71.32, 0.2, 19),
            (75.53, 76.69, 0.4, 24),
            (77.56, 77.89, 0.1, 33),
        ],
    }
    for metric, parts in ranges.items():
        key = "fx_" + metric.lower()
        style.RANGES[key] = parts
        series = [
            (
                label,
                style.COLORS[i],
                style.MARKS[i],
                [r.results(r.case(b, tag))[0][metric] for b in p.BITS],
            )
            for i, (tag, label) in enumerate(MAIN)
        ]
        yield (
            key,
            style.lineplot(
                key,
                f"Pose {metric} (selected MambaPose features at INT32)",
                series,
                metric,
            ),
        )


def main():
    style.style()
    FOLDER.mkdir(exist_ok=True, parents=True)
    with PdfPages(
        r.OUT / "figures.pdf",
        metadata={"Title": "SS2D and activation outputs", "CreationDate": None},
    ) as pdf:
        save(pdf, "a7", interval_plot())
        for key, fig in curves():
            save(pdf, key, fig)
        save(pdf, "regions", regional())


if __name__ == "__main__":
    main()
