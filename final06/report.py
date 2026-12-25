"""Summarize frozen choices separately from post-selection measurements."""

from .ap_view import description, publish
from .layer_plan import HERE
from .protocol import RUN, read

DETECTOR = {
    "w8": "8 位元基準",
    "compact": "先前精簡版",
    "parent": "融合區初篩版本",
    "uniform": "均勻校準",
    "boundary": "加強門檻附近的位置",
    "occupancy": "同時考慮物件大小",
    "rolled": "錯開位置的對照",
}


def main():
    m = RUN / "m04/study"
    s = RUN / "s16"
    publish()
    base = read(HERE / "reference71.json")["rows"]["w8"]["AP"]
    scores = read(m / "paired.json")
    table = read(m / "encoding.json")
    detector = read(s / "formal.json")
    structure = read(s / "reduction.json")
    labels = {v["key"]: DETECTOR.get(k, k) for k, v in structure["models"].items()}
    pipeline = read(RUN / "pipeline.json")
    lines = [
        "# 第 06 組單模型實驗與影片串接",
        "",
        "完整系統的正式基準為 Pose AP 70.941。請看[系統量化成績](system/RESULTS.md)與[整合表](system/index.html)。下方 M04 表格使用另一批固定人框。",
        "",
        "兩個模型都先在開發集決定設定，再檢查固定的正式評估集。舊研究已看過這些評估集，結果屬探索性比較。",
        "",
        "## M04 姿態模型",
        "",
        f"初篩選定「{description(scores['chosen'])[0]}」。下表每組使用相同的 5,000 張 COCO 影像及 104,125 個固定人框，8 位元基準為 {base:.3f} AP。",
        "",
        "[比較所有分區、訓練和歷史成績](AP.md) · [互動表](AP.html)",
        "",
        "| 設定 | AP | 比 8 位元 | 整數模型 MB |",
        "|---|---:|---:|---:|",
    ]
    for label in scores["profiles"]:
        ap = scores["AP"][label]
        lines.append(
            f"| {description(label)[0]} | {ap:.3f} | {ap - base:+.3f} | {table[label]['raw']['model_bytes'] / 1e6:.3f} |"
        )
    lines.extend(
        [
            "",
            "配對重抽 1,000 次，區間未校正多重比較。",
            "",
            "| 比較 | AP 差值 | 95% 區間 |",
            "|---|---:|---|",
        ]
    )
    for name, row in scores["differences"].items():
        lo, hi = row["CI95"]
        left, right = name.split("_minus_")
        lines.append(
            f"| {description(left)[0]} 減去 {description(right)[0]} | {row['delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
        )
    lines.extend(
        [
            "",
            "## S16",
            "",
            f"開發集選定「{DETECTOR[structure['default']]}」。BBAT 採 683 張，MLB 採 408 張。球 AP 使用完整候選分數，F1 門檻 0.275。",
            "",
            "| 設定 | BBAT 球 AP | MLB 球 F1 |",
            "|---|---:|---:|",
        ]
    )
    for key, row in detector["rows"].items():
        lines.append(
            f"| {labels[key]} | {100 * row['bbat']['ball_ap']['AP50_95']:.3f} | {100 * row['mlb']['ball']['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 影片串接",
            "",
            f"共 {pipeline['frames']} 幀，{pipeline['persons']} 人次。與 06 浮點參考在 IoU 至少 0.5 的人框中配對到 {pipeline['matched_joints']} 個關節，位移中位數 {pipeline['median_px']:.2f} 像素，第 90 百分位 {pipeline['p90_px']:.2f} 像素。這是對參考輸出的偏移量，影片缺乏人工真值。",
            "",
            "[影片輸出](video_06.json) · [佇列狀態](STATUS.md)",
        ]
    )
    path = RUN / "results.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    main()
