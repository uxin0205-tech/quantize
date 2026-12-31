"""Separate compact numerical tables for the figures and printable comparison."""

import act_plan as p
import matplotlib.pyplot as plt
from activation_plots import STYLES, style
from matplotlib.backends.backend_pdf import PdfPages

INK = "#173448"
BLUE = "#165a90"
TEAL = "#076e62"


def page(number, title, description):
    fig = plt.figure(figsize=(10.5, 10.6))
    fig.text(
        0.055,
        0.955,
        "YOLO  /  MambaPose       •       Fixed PTQ weights",
        size=10.5,
        weight="bold",
        color=TEAL,
    )
    fig.text(0.945, 0.955, f"{number:02}", ha="right", size=12, color=TEAL)
    fig.text(0.055, 0.907, title, size=21, weight="bold", color=INK)
    fig.text(0.055, 0.873, description, size=10.5, color="#435b6c")
    return fig


def block(fig, index, name, head, body, caption, widths=None):
    top = 0.822 - 0.263 * index
    fig.text(0.055, top, name, size=13, weight="bold", color=INK, va="center")
    if widths is None:
        widths = [1] * len(head)
    weights = [w / sum(widths) for w in widths]
    view = fig.add_axes([0.055, top - 0.199, 0.89, 0.176])
    view.axis("off")
    tab = view.table(
        cellText=body,
        colLabels=head,
        colWidths=weights,
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.2)
    for (r, c), cell in tab.get_celld().items():
        cell.set_linewidth(0.8)
        cell.set_edgecolor("white")
        txt = cell.get_text()
        if r == 0:
            cell.set_facecolor(INK)
            txt.set_color("white")
            txt.set_fontweight("bold")
        else:
            cell.set_facecolor("#eff5f8" if r % 2 else "#f8fafb")
            txt.set_color(TEAL if c == 0 else INK)
            txt.set_fontweight("bold" if c == 0 else "normal")
    fig.text(0.055, top - 0.219, caption, color="#476173", size=9.2, va="center")


def f(value):
    return f"{float(value):.4f}"


def d(value):
    return f"{float(value):+.4f}" if float(value) != 0 else "0.0000"


def check(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for tab in ax.tables:
            for cell in tab.get_celld().values():
                assert (
                    cell.get_text().get_window_extent(renderer).width
                    < cell.get_window_extent(renderer).width - 1
                ), cell.get_text().get_text()
    assert all(t.get_window_extent(renderer).x1 < fig.bbox.width for t in fig.texts)


def pages():
    info = p.read(p.OUT / "experiment.json")
    primary = info["primary"]
    records = info["results"]
    name = STYLES[primary][0]
    a = [f"A{r['bits']}" for r in records]

    def simple(fields, rows=records):
        return [
            [b, *(f(r[c]) for c in fields.split())]
            for b, r in zip(a, rows, strict=True)
        ]

    equal = p.rows(p.OUT / "tables/equal_width.csv")
    det = [
        r
        for r in p.rows(p.OUT / "tables/detectors.csv")
        if r["detector"].startswith("uniform")
    ]
    matrix = p.rows(p.OUT / "tables/factorial.csv")
    ref = info["original_AP"]
    fig = page(
        1,
        "Activation precision",
        f"{name}    /    COCO val2017, 5,000 images    /    Original A8 Pose AP {ref:.4f}",
    )
    block(
        fig,
        0,
        "Pose accuracy",
        ["Bits", "AP", "AP50", "AP75", "Δ vs A8", "95% interval", "Δ vs orig."],
        [
            [
                b,
                f(r["AP"]),
                f(r["AP50"]),
                f(r["AP75"]),
                d(r["delta"]),
                f"[{d(r['low_95'])}, {d(r['high_95'])}]",
                d(r["original_delta"]),
            ]
            for b, r in zip(a, records, strict=True)
        ],
        "Δ vs A8 uses this table’s A8 row. The paired interval uses 10,000 resamples. The last column uses original A8.",
        [0.72, 0.98, 0.98, 0.98, 1.08, 2.48, 1.18],
    )
    block(
        fig,
        1,
        "Pose AP and arm localization",
        ["Bits", "Both", "YOLO only", "Pose only", "Wrists", "Elbows", "Combined"],
        simple("AP yolo_only_AP pose_only_AP wrists elbows arms"),
        "One model varies at a time in the two ‘only’ columns. The other stays at A8. The last three columns show PCK in %.",
    )
    block(
        fig,
        2,
        "YOLO object detection",
        ["Bits", "Person", "Ball", "Bat", "BBAT Ball", "BBAT Bat", "MLB Ball"],
        simple("person_AP ball_AP bat_AP bbat_ball_AP bbat_bat_AP mlb_ball_AP"),
        "Person, Ball and Bat use COCO. BBAT uses 683 validation images and MLB uses 408 test images.",
    )
    yield fig
    fig = page(
        2,
        "Cross-model comparison",
        "Pose AP    /    Row labels give YOLO precision. Column headers give MambaPose precision.",
    )
    methods = [primary] + [
        m
        for m in ("grouped", "input", "protected", "scaled")
        if m in info["policies"] and m != primary
    ]
    for j, method in enumerate(methods[:3]):
        rows = [r for r in matrix if r["scope"] == method]
        body = []
        for b in p.BITS:
            line = [r for r in rows if int(r["yolo_bits"]) == b]
            assert [int(r["pose_bits"]) for r in line] == list(p.BITS)
            body.append([f"A{b}", *(f(r["AP"]) for r in line)])
        notes = {
            "input": "Only matrix inputs change. The two input-only A8 models reproduce the original results.",
            "scaled": "Layer boundaries and matrix inputs share the requested precision. Three pre-normalization scales have extra range.",
            "compact": "Every feature code uses the requested width. Large INT16 scale fields count in units of 32.",
            "grouped": "The same groups with literal INT16 steps. The upper limit of 32,767 causes clipping at low bit widths.",
            "protected": "Four Transformer outputs remain at A8. Other feature codes use the requested width.",
        }
        block(fig, j, STYLES[method][0], ["YOLO", *a], body, notes[method])
    yield fig
    fig = page(
        3,
        "Activation settings",
        "Both models share a nominal precision. Only the fourth setting keeps four selected features at A8.",
    )
    for j, k in enumerate(("AP", "AP50", "AP75")):
        body = [
            [
                f"A{b}",
                *(
                    f(
                        next(
                            r[k]
                            for r in equal
                            if r["scope"] == scope and int(r["bits"]) == b
                        )
                    )
                    for scope in info["policies"]
                ),
            ]
            for b in p.BITS
        ]
        block(
            fig,
            j,
            "Pose " + k,
            ["Bits", *(STYLES[m][0] for m in info["policies"])],
            body,
            [
                "The first setting quantizes matrix inputs. The second adds layer boundaries with the original scale limits.",
                "Three wider pre-normalization scales leave the activation bit width unchanged.",
                "The last two settings use identical groups. The final setting uses either 1 or 32 as the unit of each INT16 scale.",
            ][j],
            [0.61] + [1.37] * len(info["policies"]),
        )
    yield fig
    fig = page(
        4,
        "Ball and bat details",
        "YOLO    /    All feature boundaries    /    MambaPose does not change these scores.",
    )
    for j, (source, key) in enumerate(
        [("BBAT Ball", "bbat_ball"), ("BBAT Bat", "bbat_bat"), ("MLB Ball", "mlb_ball")]
    ):
        cols = ["AP", "AP50", "AP75", "precision", "recall", "f1"]
        block(
            fig,
            j,
            source,
            ["Bits", "AP", "AP50", "AP75", "Precision", "Recall", "F1"],
            simple(" ".join(key + "_" + k for k in cols), det),
            [
                "BBAT validation    /    393 ball annotations    /    Precision, recall and F1 at confidence 0.275.",
                "BBAT validation    /    539 bat annotations    /    Precision, recall and F1 at confidence 0.15.",
                "MLB test    /    408 ball annotations    /    Precision, recall and F1 at confidence 0.275.",
            ][j],
        )
    yield fig
    fig = page(
        5,
        "COCO object detection",
        "YOLO    /    5,000 images    /    The COCO sports ball category includes multiple sports.",
    )
    for j, (source, key) in enumerate(
        [("Person", "person"), ("Sports ball", "ball"), ("Baseball bat", "bat")]
    ):
        block(
            fig,
            j,
            source,
            ["Bits", "AP", "AP50", "AP75", "Matrix AP", "AP50", "AP75"],
            [
                [
                    b,
                    *(
                        f(r[key + "_" + m])
                        for r in (z, t)
                        for m in ("AP", "AP50", "AP75")
                    ),
                ]
                for b, z, t in zip(
                    a,
                    det,
                    [
                        u
                        for u in p.rows(p.OUT / "tables/detectors.csv")
                        if u["detector"].startswith("input")
                    ],
                    strict=True,
                )
            ],
            "First three AP columns include feature boundaries. The final three use only matrix inputs.",
        )
    yield fig
    fig = page(
        6,
        "MambaPose channel groups",
        "Literal INT16 steps    /    Within each row, the detector and the person crops remain identical.",
    )
    costs = p.rows(p.OUT / "tables/group_costs.csv")
    lookup = {(int(r["bits"]), int(r["max_group"])): r for r in costs}
    limits = (16, 8, 4, 2)
    for i, (key, title, caption) in enumerate(
        [
            (
                "AP",
                "Pose AP",
                "Columns show the maximum group size in channels. The 18 selected Transformer features keep two channels per scale.",
            ),
            (
                "vs_g16_delta",
                "AP change from the 16-channel limit",
                "The reference column uses at most 16 channels per scale. Positive values indicate higher AP at the same code width.",
            ),
            (
                "ideal_bpv",
                "Estimated bits per MambaPose value",
                "Each value includes its share of the group scale. Estimates assume bit packing and exclude alignment and scratch space.",
            ),
        ]
    ):
        fmt = d if i == 1 else f
        body = [[f"A{b}", *(fmt(lookup[b, n][key]) for n in limits)] for b in p.BITS]
        block(fig, i, title, ["Bits", *(f"Max. {n}" for n in limits)], body, caption)
    yield fig
    fig = page(
        7,
        "Activation range and saturation",
        "MambaPose    /    Same crops, code width and channel groups. Only the range of ordinary scale factors changes.",
    )
    rr = p.rows(p.OUT / "tables/range_check.csv")
    block(
        fig,
        0,
        "Pose AP",
        [
            "Bits",
            "Standard",
            "INT32",
            "Two units",
            "Δ vs std.",
            "95% interval",
            "Δ vs INT32",
        ],
        [
            [
                b,
                f(r["literal_AP"]),
                f(r["range_AP"]),
                f(r["compact_AP"]),
                d(r["vs_g16_delta"]),
                f"[{d(r['vs_g16_low_95'])}, {d(r['vs_g16_high_95'])}]",
                d(r["vs_range_delta"]),
            ]
            for b, r in zip(a, rr, strict=True)
        ],
        "The two-unit setting uses INT16 scale fields. The interval compares it with standard INT16 at the same code width.",
        [0.65, 1.04, 0.92, 1.02, 1.1, 2.4, 1.19],
    )
    block(
        fig,
        1,
        "Clipped values and use of the extended range",
        [
            "Bits",
            "Standard",
            "INT32",
            "Two units",
            "Extended groups",
            "Share (%)",
            "Crops",
        ],
        [
            [
                b,
                *(
                    f"{int(r[j]):,}"
                    for j in (
                        "literal_clipped",
                        "range_clipped",
                        "compact_clipped",
                        "extended_groups",
                    )
                ),
                f(r["extended_pct"]),
                f"{int(r['boxes']):,}",
            ]
            for b, r in zip(a, rr, strict=True)
        ],
        "Share is the percentage of ordinary MambaPose groups whose scale exceeds 32,767. The first three columns count clips.",
        [0.65, 1.16, 0.85, 1.08, 1.8, 1.08, 0.9],
    )
    block(
        fig,
        2,
        "Estimated storage and maximum magnitude",
        [
            "Bits",
            "Std. bit/value",
            "INT32 bit/value",
            "Two units bit/value",
            "Std. limit",
            "INT32 limit",
            "Two units limit",
        ],
        [
            [
                b,
                *(f(r[j]) for j in ("literal_bpv", "range_bpv", "compact_bpv")),
                *(
                    f"{int(r[j]):,}"
                    for j in ("literal_limit", "matched_limit", "compact_limit")
                ),
            ]
            for b, r in zip(a, rr, strict=True)
        ],
        "Estimates include codes and scales. The last three columns give the maximum magnitude for ordinary MambaPose groups.",
        [0.6, 1.35, 1.53, 1.86, 1.06, 1.12, 1.5],
    )
    yield fig


if __name__ == "__main__":
    style()
    with PdfPages(
        p.OUT / "tables.pdf", metadata={"Title": "Activation measurements"}
    ) as pdf:
        for i, fig in enumerate(pages()):
            check(fig)
            if i == 0:
                fig.savefig(p.OUT / "ap_table.png", dpi=170)
            pdf.savefig(fig)
            plt.close(fig)
            print("Saved page", i + 1)
