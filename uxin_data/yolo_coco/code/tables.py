"""Print-friendly, separate tables. Positive deltas always mean higher AP than FP32."""

from assemble import DEST, FILES, POINTS, REPORT
from charts import COND, GRAY, INK, META, PALETTE, plt
from matplotlib.backends.backend_pdf import PdfPages
from study import AP, GROUPS, NAMES


def row_values(r):
    return [
        *(
            f"{r[p + n + '_AP']:+.3f}" if p else f"{r[n + '_AP']:.3f}"
            for n in AP
            for p in ("", "delta_")
        ),
        f"{r['file_MB']:.3f}",
        f"{r['file_reduction_pct']:.2f}%",
    ]


def table(
    title, subtitle, columns, widths, rows, colors=None, notes=None, lead=2, meta=None
):
    n = len(rows)
    height = 3.1 + 0.345 * n
    fig, ax = plt.subplots(figsize=(12.7, height))
    fig.subplots_adjust(
        left=0.052, right=0.967, bottom=0.91 / height, top=1 - 1.51 / height
    )
    ax.axis("off")
    fig.text(0.052, 1 - 0.5 / height, title, weight="bold", fontsize=17)
    fig.text(0.052, 1 - 0.84 / height, subtitle, fontsize=11, color=GRAY)
    fig.text(
        0.052,
        1 - 1.16 / height,
        meta or META + "   •   YOLO S16 bounding boxes   •   IoU 0.50–0.95",
        fontsize=10.6,
        color=GRAY,
    )
    tab = ax.table(
        cellText=rows,
        colLabels=columns,
        colWidths=widths,
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (i, j), cell in tab.get_celld().items():
        cell.set_linewidth(0)
        if i == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#e6eff4" if i == 1 else "#f1f5f8" if i % 2 else "white")
            if j < lead:
                cell.set_text_props(
                    color=colors[i - 1] if colors and j == 0 else INK,
                    weight="bold" if j == 0 else "normal",
                )
    fig.canvas.draw()
    for cell in tab.get_celld().values():
        assert (
            cell.get_text().get_window_extent().width
            < cell.get_window_extent().width - 2
        ), cell.get_text().get_text()
    for i, note in enumerate(notes or []):
        fig.text(0.052, (0.55 - i * 0.245) / height, note, fontsize=9.9, color=GRAY)
    return fig


def build_tables(models, groups):
    base = models["fp32"]
    cols = ["Person", "Δ AP", "Ball", "Δ AP", "Bat", "Δ AP", "File MB", "Saved"]
    notes = [
        "Δ AP = model minus FP32, in points. File size uses decimal MB. Savings compare the .qms file with the source .pt file.",
        "The minimum score is 0.25 for COCO person detections and 0.001 for BBAT baseball and bat detections.",
    ]
    with PdfPages(DEST / "tables.pdf") as book:
        first = table(
            "Quantization results",
            "The four entries in each configuration follow Backbone, Neck, Person Head and Ball & Bat Head.",
            ["Configuration", *cols],
            [0.236, 0.096, 0.096, 0.09, 0.09, 0.09, 0.09, 0.106, 0.106],
            [
                [models[k]["configuration"], *row_values(models[k])]
                for k in POINTS
                if k in models
            ],
            notes=notes,
            lead=1,
        )
        book.savefig(first)
        plt.close(first)
        weights = table(
            "Convolution weights before and after quantization",
            "Each row compares the same 19,774,528 weights across 153 layers with their FP32 values.",
            [
                "Configuration",
                "Conv. MB",
                "Saved",
                "MAE",
                "RMSE",
                "Relative L2",
                "Zeros",
                "File MB",
            ],
            [0.236, 0.109, 0.106, 0.114, 0.114, 0.115, 0.100, 0.106],
            [
                [
                    r["configuration"],
                    f"{r['conv_bytes'] / 1e6:.3f}",
                    f"{r['conv_reduction_pct']:.2f}%",
                    f"{r['mae']:.6f}",
                    f"{r['rmse']:.6f}",
                    f"{r['rel_l2_pct']:.3f}%",
                    f"{r['zero_pct']:.3f}%",
                    f"{r['file_MB']:.3f}",
                ]
                for r in (models[k] for k in POINTS)
            ],
            meta="YOLO S16   •   Batch normalization folded   •   Biases, lookup tables and activations excluded from weight errors",
            notes=[
                "Conv. MB includes group metadata before QMS compression. Saved compares this amount with FP32. File MB covers the full .pt or .qms file.",
                "MAE, RMSE and relative L2 compare dequantized weights with FP32. Zeros is the percentage of weights exactly equal to zero.",
            ],
            lead=1,
        )
        book.savefig(weights)
        plt.close(weights)
        for i, g in enumerate(GROUPS):
            if g not in groups:
                continue
            rows = groups[g]
            if i < 4:
                rows = sorted(
                    rows,
                    key=lambda r: (
                        -r["bits"],
                        ["N", "C", "LSQ", "H", "W", "Tri+"].index(r["method"]),
                    ),
                )
            labels = ["FP32"]
            colors = [INK]
            for r in rows:
                if i < 4:
                    label = r["method"] + (
                        " (3b)" if r["bits"] == 3 else f" {r['bits']}b"
                    )
                elif i == 4:
                    label = (
                        r["method"].replace(" + Z1FP", "")
                        + str(r["bits"])
                        + (" + Z1FP" if "+" in r["method"] else "")
                    )
                else:
                    label = r["run"]
                labels.append(label)
                colors.append(PALETTE.get(r["method"], INK))
            subtitle = (
                NAMES[i] + " sweep" + COND[i]
                if i < 4
                else "Calibration of the Ball & Bat Head" + COND[3]
                if i == 4
                else "Neck H5 with Person Head C7 and Ball & Bat Head H6. Each QAT row is one seed."
            )
            fig = table(
                NAMES[i] + " AP",
                subtitle,
                ["Model", *cols],
                [0.183, 0.11, 0.09, 0.098, 0.09, 0.098, 0.09, 0.119, 0.122],
                [
                    [text, *row_values(r)]
                    for text, r in zip(labels, [base, *rows], strict=True)
                ],
                colors,
                notes,
                1,
            )
            book.savefig(fig)
            root = REPORT / FILES[i]
            target = "ap_table" if i == 0 else "coco_tables" if i == 5 else "tables"
            fig.savefig(root / (target + ".pdf"))
            if i == 0:
                fig.savefig(root / (target + ".png"), dpi=175)
                fig.savefig(root / (target + ".svg"), metadata={"Date": None})
            plt.close(fig)
