"""Offline reader. Charts are pre-rendered by Matplotlib and separate from the tables."""

import base64
import json

import act_plan as p
from activation_book import value
from width_data import BITS, OUT, STANDARD

SIMPLE = "簡化版，10 處使用 INT32 步階。只改一側時，另一側固定 A8。"
EXTENDED = "延伸版，28 處使用 INT32 步階。只改一側時，另一側固定 A8。"
CHARTS = {
    "simple_ap": ("簡化版 · Pose AP", SIMPLE),
    "yolo_delta": (
        "YOLO · 人框、球和球棒的 AP 差",
        "固定 YOLO PTQ 權重。每條線分別以該類別的 A8 為基準。",
    ),
    "step_ap": (
        "固定 YOLO A7 · 三種步階",
        "三條線分別顯示延伸版、簡化版和一般版。三版在 A8 與 A7 完全重疊。",
    ),
    "simple_ap50": ("簡化版 · Pose AP50", SIMPLE),
    "simple_ap75": ("簡化版 · Pose AP75", SIMPLE),
    "simple_yolo": (
        "簡化版 · 調整 YOLO",
        "每條線固定一個 MambaPose 位元。特徵與矩陣輸入一起改變。",
    ),
    "simple_mamba": (
        "簡化版 · 調整 MambaPose",
        "每條線固定一個 YOLO 位元。相同顏色使用相同人框。",
    ),
    "person_ap": (
        "YOLO · Person AP",
        "COCO val2017 人框。實線同時量化輸入和層間特徵，虛線只量化卷積輸入。",
    ),
    "ball_ap": (
        "YOLO · Ball AP",
        "BBAT 驗證集的球框。實線同時量化輸入和層間特徵，虛線只量化卷積輸入。",
    ),
    "bat_ap": (
        "YOLO · Bat AP",
        "BBAT 驗證集的球棒框。實線同時量化輸入和層間特徵，虛線只量化卷積輸入。",
    ),
    "storage": (
        "簡化版 · 特徵寫入量",
        "以各組碼值對齊整數個 byte 估算。每張圖固定 2.2042 個人框，含步階。",
    ),
    "pose_ap": ("延伸版 · Pose AP", EXTENDED),
    "pose_ap50": ("延伸版 · Pose AP50", EXTENDED),
    "pose_ap75": ("延伸版 · Pose AP75", EXTENDED),
    "grid_yolo": ("延伸版 · 調整 YOLO", "每條線固定一個 MambaPose 位元。"),
    "grid_mamba": (
        "延伸版 · 調整 MambaPose",
        "每條線固定一個 YOLO 位元。相同顏色使用相同人框。",
    ),
    "mamba_ap": (
        "固定 YOLO A7 · 末端分組",
        "延伸版。只改 Transformer 的 within_norm 輸出所使用的通道分組。",
    ),
    "groups": (
        "固定 YOLO A7 · 四個分組大小",
        "一般版。只改 Transformer 的 within_norm 輸出。每組的步階欄位仍是 INT16。",
    ),
    "crowdpose": (
        "CrowdPose · PCK@0.10",
        "延伸版使用 2,000 張驗證圖的標註人框，排除 YOLO 對人框的影響。",
    ),
}


def numeric(filename):
    return [
        {k: value(v) for k, v in row.items()}
        for row in p.rows(OUT / (filename + ".csv"))
    ]


def dataset():
    payload = {k: numeric(k) for k in ("selection", "simple", "literal")}
    rows = numeric("detector_intervals")
    payload["det"] = {
        b: {
            r["metric"]: r
            for r in rows
            if r["detector"] == f"uniform{b}" and r["metric"] in STANDARD
        }
        for b in BITS
    }
    assert all(len(d) == 3 for d in payload["det"].values())
    return payload


def main():
    payload = dataset()
    charts = {}
    assert set(CHARTS) == {f.stem for f in (OUT / "figures").glob("*.png")}
    for key, (title, note) in CHARTS.items():
        svg = (OUT / "figures" / (key + ".svg")).read_bytes()
        # The SVG loaded by img remains sharp during browser zoom.
        charts[key] = {
            "title": title,
            "note": note,
            "pic": "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii"),
        }
    payload["charts"] = charts
    template = (p.CODE / "widths.html.in").read_text()
    text = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    assert "</script" not in text and template.count("%%DATA%%") == 1
    (OUT / "index.html").write_text(template.replace("%%DATA%%", text))
    print(len(charts), "embedded charts and 75 bit pairs")


if __name__ == "__main__":
    main()
