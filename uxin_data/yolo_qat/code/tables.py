"""Printable numerical tables separate from the Matplotlib plots."""

import json
import sys

from charts import AUDIT, DEST, GRID, INK, LABELS, STYLES, SUB, PdfPages, np, plt, rows
from matplotlib.patches import Rectangle

CJK = ["DejaVu Sans", "Droid Sans Fallback"]
LABEL = {"PTQ": "PTQ", "inherited": "QAT ×1", "reduced": "QAT ×1/20"}
HEADS = ["COCO 人框", "COCO Pose", "BBAT 棒球", "BBAT 球棒"]
KEYS = list(LABELS)


def method(r):
    return r["backbone"] + "  " + LABEL[r["condition"]]


def number(r, k, places=3, delta=False):
    val = r[k]
    if val == "":
        return "—"
    return format(float(val), ("+" if delta else "") + "." + str(places) + "f").replace(
        "-", "−"
    )


def numbers(r, keys):
    return [number(r, k) for k in keys]


def page(pdf, title, sub, heads, body, widths, note):
    fig = plt.figure(figsize=(12.6, 8.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    cells = []

    def label(x, y, s, width, align="left", size=11, c=INK, bold=False):
        t = ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontfamily=CJK,
            color=c,
            fontsize=size,
            weight="bold" if bold else "normal",
        )
        cells.append((t, width))

    label(0.04, 0.93, title, 0.92, size=19, bold=True)
    label(0.04, 0.877, sub, 0.92, c=SUB, size=11.3)
    label(0.04, 0.059, note, 0.878, c=SUB, size=10.7)
    label(0.96, 0.059, str(pdf.get_pagecount() + 1), 0.036, align="right", c=SUB)
    assert len(widths) == len(heads)
    x = 0.04 + 0.92 * np.cumsum([0, *widths]) / sum(widths)
    bands = sum(1 for r in body if r is None)
    h = min(0.072, 0.717 / (1 + len(body) - 0.72 * bands))
    y = 0.83
    stripe = 0
    for i, row in enumerate([heads, *body]):
        if row is None:
            ax.plot([0.04, 0.96], [y, y], color=GRID, lw=0.9)
            y -= h * 0.28
            stripe = 0
            continue
        assert len(row) == len(heads)
        if not i or stripe % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (0.04, y - h),
                    0.92,
                    h,
                    facecolor=INK if not i else "#f1f5f7",
                    edgecolor="none",
                )
            )
        for j, s in enumerate(row):
            color = INK if i else "white"
            if i and not j and s[:2] in STYLES:
                color = STYLES[s[:2]][0]
            label(
                x[j] + 0.008 if not j else x[j + 1] - 0.008,
                y - h * 0.5,
                s,
                x[j + 1] - x[j] - 0.0135,
                "left" if not j else "right",
                size=10.5 if not i or len(body) > 17 else 11,
                c=color,
                bold=not i or not j,
            )
        y -= h
        stripe += 1
    ax.plot([0.04, 0.96], [y, y], color=GRID, lw=0.9)
    fig.canvas.draw()
    for t, space in cells:
        box = t.get_window_extent(fig.canvas.get_renderer())
        assert box.width / fig.bbox.width <= space, (
            t.get_text(),
            round(box.width / fig.bbox.width, 4),
            space,
        )
        assert box.x0 >= 0 and box.x1 < fig.bbox.width
    pdf.savefig(fig)
    plt.close(fig)


def grouped(data, fn):
    out = []
    previous = None
    for row in data:
        assert row["backbone"] == "C6"
        group = row.get("condition", row.get("divisor"))
        if previous is not None and group != previous:
            out.append(None)
        out.append(fn(row))
        previous = group
    return out


def scores(pdf, summary, data):
    ref = json.loads((AUDIT / "validation.json").read_text())
    confirm = rows(AUDIT / "confirmation.csv")
    assert [r["n"] for r in confirm] == ["2", "2"]
    baseline = next(r for r in summary if r["condition"] == "PTQ")

    def line(r):
        return [
            ("複驗 " + LABEL[r["condition"]]) if r["n"] == "2" else method(r),
            r["n"],
            *numbers(r, KEYS),
            number(r, "MiB"),
            *[
                number({k: float(r[k]) - float(baseline[k])}, k, delta=True)
                if r["condition"] != "PTQ"
                else "—"
                for k in ("person_AP", "pose_AP")
            ],
        ]

    original = [
        "原始系統",
        "1",
        number(ref, "original_person_AP"),
        number(ref, "original_pose_AP"),
        *(["—"] * 5),
    ]
    page(
        pdf,
        "YOLO QAT  /  C6 · H5 · C7 · H6 正式驗證  ·  No-flip",
        "只更新 H5。×1 沿用原學習率，×1/20 將兩個學習率除以 20。Δ 相對於 C6 PTQ。複驗只看沒有參與學習率篩選的 1222、1223。",
        ["配置", "次數", *HEADS, "MiB", "Δ 人框", "Δ Pose"],
        [
            original,
            None,
            *(line(r) for r in summary),
            None,
            *(line(r) for r in confirm),
        ],
        [1.67, 0.57, 1.09, 1.13, 1.07, 1.07, 0.81, 0.82, 0.82],
        "COCO val2017 有 5,000 張，BBAT formal-val 有 683 張。四項均為 AP。原始系統使用自己的 MambaPose。容量只計 YOLO 權重檔。",
    )

    def more(r):
        return [
            method(r),
            r["seed"] or "—",
            *numbers(r, KEYS),
            *numbers(r, ["endpoints", "mlb_F1"]),
            f"{int(r['bytes']):,}",
        ]

    page(
        pdf,
        "正式驗證  /  7 份 C6 模型的原圖結果",
        "Pose AP 使用各自的人框和固定的 MambaPose W6/4/6/7。端點誤差在球棒標註框對角線的 10% 內計為命中。",
        ["配置", "種子", *HEADS, "端點 %", "MLB F1", "QMS (B)"],
        grouped(data, more),
        [1.66, 0.63, 1.10, 1.13, 1.07, 1.07, 0.83, 0.89, 1.22],
        "AP 與 F1 使用百分制。棒球、球棒和端點使用 BBAT formal-val 的 683 張原圖。MLB 球 F1 使用另一組 408 張測試影像。",
    )


def development(pdf, data):
    keys = [
        "dev_" + k
        for k in ("person_AP", "ball_AP", "bat_AP", "ball_F1", "bat_F1", "endpoints")
    ]

    def line(r):
        return [method(r), r["seed"] or "—", *numbers(r, keys), number(r, "dev_loss8")]

    page(
        pdf,
        "YOLO 開發集  /  原圖三項 AP 與偵測指標",
        "原圖 no-flip。人框採 COCO train2017 的 384 張，球與球棒採 BBAT 600 張。端點命中門檻為標註框對角線的 10%。",
        [
            "配置",
            "種子",
            "人框",
            "球",
            "球棒",
            "球 F1",
            "球棒 F1",
            "端點 %",
            "綜合損失",
        ],
        grouped(data, line),
        [1.8, 0.76, 1, 1, 1, 1.1, 1, 1.1, 1.04],
        "綜合損失只看原圖的八項指標，越小越好。另兩項 MLB 開發集的球 AP 和 F1 收在 results.csv。",
    )


def comparisons(pdf, summary):
    ci = rows(AUDIT / "comparisons.csv")
    body = []
    for r in summary:
        if r["condition"] == "PTQ":
            continue
        if body:
            body.append(None)
        for k, field in zip(KEYS, HEADS, strict=True):
            (a,) = [
                t
                for t in ci
                if t["metric"] == k
                and t["base_condition"] == "PTQ"
                and t["backbone"] == r["backbone"]
                and t["condition"] == r["condition"]
            ]
            assert abs(float(a["delta"]) - float(r["delta_" + k])) < 1e-7
            body.append(
                [
                    method(r),
                    field,
                    number(r, k),
                    number(r, k + "_sd"),
                    *[
                        number(a, v, delta=True)
                        for v in ("delta", "low95", "high95", "low9875", "high9875")
                    ],
                ]
            )
    page(
        pdf,
        "QAT 相對於同配置 PTQ 的 AP 變化",
        "SD 是三個訓練種子之間的樣本標準差。95% 為個別區間。98.75% 沿用原先每個 AP 規劃四項比較的 Bonferroni 校正。",
        [
            "配置",
            "任務",
            "平均",
            "種子 SD",
            "Δ AP",
            "95% 下限",
            "95% 上限",
            "98.75% 下限",
            "98.75% 上限",
        ],
        body,
        [1.62, 1.31, 0.85, 0.9, 0.84, 1, 1, 1.23, 1.23],
        "COCO 以影像配對重抽 10,000 次。BBAT 以 258 個來源群組配對重抽 2,000 次。區間未納入重新訓練或挑選學習率的不確定性。",
    )


def training(pdf):
    data = rows(AUDIT / "rates.csv")
    data.sort(
        key=lambda r: (-int(r["backbone"][-1]), int(r["divisor"]), int(r["seed"]))
    )

    def line(r):
        b = r["backbone"]
        text = "×1" if r["divisor"] == "1" else "×1/" + r["divisor"]
        return [
            b + "  " + text,
            r["seed"],
            "僅篩選" if r["role"] == "pilot_only" else "已封裝",
            number(r, "baseline_NMSE", 6),
            number(r, "final_NMSE", 6),
            number(r, "ratio"),
            r["improved_images"] + " / 64",
            f"{int(r['changed_codes']):,}",
            f"{int(r['changed_multipliers']):,}",
        ]

    page(
        pdf,
        "C6 學習率篩選與訓練紀錄  /  共 8 次",
        "每次以 192 張影像訓練 4 個 epoch。NMSE 是 64 張檢核影像的人物加權特徵誤差，越低越好。比值為最終誤差除以訓練前誤差。",
        [
            "學習率",
            "種子",
            "用途",
            "起點 NMSE",
            "最終 NMSE",
            "比值",
            "改善張數",
            "改動權重碼",
            "改動乘數",
        ],
        grouped(data, line),
        [1.15, 0.75, 0.9, 1.15, 1.15, 0.77, 0.98, 1.13, 1.05],
        "先以種子 1221 對照 1/4、1/10、1/20。原篩選與單看 C6 的比值均選出 1/20，再用 1222 和 1223 檢查。篩選未使用本輪 AP。",
    )


def main():
    if sys.argv[1:] == ["training"]:
        folder = DEST.parents[1] / ".work/yolo_qat/preview"
        folder.mkdir(parents=True, exist_ok=True)
        with PdfPages(folder / "learning.pdf") as pdf:
            training(pdf)
        return
    assert not sys.argv[1:]
    summary = rows(AUDIT / "summary.csv")
    data = rows(DEST / "results.csv")
    assert len(summary) == 3 and len(data) == 7
    assert {r["evaluation"] for r in data + summary} == {"no-flip"}
    with PdfPages(
        DEST / "tables.pdf", metadata={"Title": "YOLO QAT tables", "CreationDate": None}
    ) as pdf:
        scores(pdf, summary, data)
        comparisons(pdf, summary)
        development(pdf, data)
        training(pdf)


if __name__ == "__main__":
    assert __debug__
    main()
