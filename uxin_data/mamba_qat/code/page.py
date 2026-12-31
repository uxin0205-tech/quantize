"""Prepare a local HTML report. All tables, controls and SVG images are inline."""

import argparse
import base64
import json
from html import escape
from pathlib import Path

from publication import Y_SHORT, View, band, delta, read, setting

CHARTS = {
    "pose_ap": (
        "Pose AP",
        "每個點是 3 個種子的平均值，灰色虛線是補訓前的 PTQ。",
    ),
    "pose_ap50": ("AP50", "OKS 門檻為 0.50，三條線分別代表三種 QAT 更新方式。"),
    "pose_ap75": (
        "AP75",
        "OKS 門檻為 0.75。縱軸的雙斜線標出省略區間。精確差距見表格。",
    ),
    "combined": (
        "YOLO 串接",
        "每列固定姿態訓練方式，再比較 3 種 YOLO 設定。灰色虛線標出雙 PTQ。",
    ),
    "paired": (
        "AP 分差",
        "圓點、方塊與三角形是平均分差。橫線為配對 95% 區間，基準為雙 PTQ。",
    ),
    "training": (
        "訓練曲線",
        "第 0 輪設為 100%。數值越低，代表輸出向量越接近 W8 教師。各區從相同的 PTQ 權重開始。",
    ),
}


def card(title, r):
    change = "Pose AP" if r["n"] == 1 else delta(r["delta"]) + " 點"
    return (
        f"<section><small>{title}</small><b>{r['AP']:.4f}<em>{change}</em></b>"
        f"<span>{Y_SHORT[r['yolo']]} ＋ {escape(setting(r))}</span></section>"
    )


def build(v):
    figs = {}
    for tag, (name, caption) in CHARTS.items():
        raw = (v.out / "figures" / (tag + ".svg")).read_bytes()
        figs[tag] = [
            name,
            caption,
            "data:image/svg+xml;base64," + base64.b64encode(raw).decode(),
        ]
    lead = ("按各方法的平均成績，建議保留雙 PTQ。" if v.best == v.ref else "") + (
        f"偵測器維持 PTQ 時，得分最高的姿態 QAT 方式是 {setting(v.qat)}，"
        f"平均 Pose AP 為 {v.qat['AP']:.4f}，相對雙 PTQ 為 {delta(v.qat['delta'])} 點。"
    )
    high = v.single
    group = v.by[high["yolo"], high["group"]]
    single = (
        f"單一配對最高為 {high['detector']} ＋ {high['pose']}，Pose AP 為 {high['AP']:.4f}。"
        f"同一訓練方式的 {group['n']} 個配對平均為 {group['AP']:.4f}。"
    )
    cards = (
        card("雙 PTQ 基準", v.ref)
        + card("只補訓姿態的最高平均", v.qat)
        + card("兩側都補訓的最高平均", v.dual)
    )

    def table(rows, keys, interval=None):
        data = []
        for r in rows:
            vals = {k: r[k] for k in keys.split()}
            if "group" in r:
                vals["label"] = setting(r, en=True)
            if interval:
                baseline = r["yolo"] == "PTQ" and r["group"] == "ptq"
                vals["ci"] = "—" if baseline else band(r, interval)
            data.append(vals)
        return data

    info = "yolo group scope method AP AP50 AP75 "
    fields = info + "delta wrists elbows "
    arms = {(r["yolo"], r["group"]): r for r in read(v.out / "arms.csv")}
    arm_rows = [arms[r["yolo"], r["group"]] for r in v.matrix]

    def subset(name):
        return table(
            [v.slices[name, r["yolo"], r["group"]] for r in v.matrix],
            info + "n delta_AP arms delta_arms",
            "arms",
        )

    data = {
        "fig": figs,
        "means": table(
            v.matrix,
            fields + "n wins pose_effect yolo_effect interaction nonpilot_AP",
            "delta",
        ),
        "raw": table(
            v.raw,
            fields
            + "detector pose person_AP ball_AP bat_AP pair_qms_bytes pose_effect yolo_effect",
            "delta",
        ),
        "sports": subset("baseball bat"),
        "ball": subset("sports ball"),
        "arms": table(
            arm_rows,
            "yolo group scope method n AP wrists elbows arms delta_arms pose_arms arm_wins",
            "arms",
        ),
        "det": table(
            v.box,
            "detector person_AP coco_ball_AP coco_bat_AP ball_AP bat_AP endpoints mlb_AP",
        ),
    }
    text = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    encoded = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    text = (
        text.replace("@@CARDS@@", cards)
        .replace("@@LEAD@@", escape(lead))
        .replace("@@SINGLE@@", escape(single))
        .replace("@@DATA@@", encoded)
    )
    assert "@@" not in text
    (v.out / "index.html").write_text(text, encoding="utf-8")
    print("Offline HTML", len(data["raw"]), "pairs", len(text), "characters")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview", action="store_true")
    build(View(cli.parse_args().preview))
