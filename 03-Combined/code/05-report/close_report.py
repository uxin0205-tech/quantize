"""Refresh the local, offline report. Keeps the committed 1226 snapshot untouched."""

import base64
import csv
import hashlib
import io
import re
import zipfile
from html import escape
from statistics import mean
from unittest.mock import patch

from final06.protocol import ROOT, read, sha
from final06.system_catalog import save_text
from research06 import report as r
from research06.report import csv_rows, disclosure, render, tab
from study_plots import forest, sensitivity, thresholds

W = r.WORK
FOLD = W / "crop-folds"
PROJ = W / "projection"
GEOMETRY = W / "projection-geometry"
ROUTE = W / "deployment-path"
AUDIT = W / "audit"
OKS = W / "pose-oks"
EXTRA = W / "followup"
FIGURES = {}
Y, M, C = "01-YOLO", "02-MambaPose", "03-Combined"
PAIRS = {
    "combined": "同時更換兩種監督",
    "detector": "裁切尺度主效應",
    "pose": "同格座標主效應",
    "interaction": "兩個方法的交互作用",
}
HEADS = {
    "codes-compact": "只改編碼 − 原精簡版",
    "codes-both": "只改編碼 − 同時改兩項",
    "codes-equal": "裁切加權 − 等權",
    "codes-shuffle": "裁切加權 − 錯配",
    "mixed-codes": "按步幅選參數 − 只改編碼",
}


def figure(filename, alt, svg):
    FIGURES[filename] = svg
    data = base64.b64encode(svg.encode()).decode()
    return f'<img class="summary-plot" src="data:image/svg+xml;base64,{data}" alt="{escape(alt)}">'


def path_analysis():
    data = csv_rows(ROUTE / "scores.csv")
    rec = read(ROUTE / "checked.json")
    assert rec["scores"] == sha(ROUTE / "scores.csv") and rec["matched_images"] == 5000
    labels = [
        "先換 MambaPose",
        "再換 YOLO",
        "平衡版 − 原始系統",
        "平衡版 − 雙 W8",
        "平衡版 − 整數最高分",
        "平衡版 − 精簡版",
    ]
    vals = [
        (label, *[float(row[k]) for k in ("delta", "lower", "upper")])
        for label, row in zip(labels, data, strict=True)
    ]
    svg = forest(
        "平衡版的 0.278 AP 差距出現在哪一步？",
        "前兩項依序替換姿態模型與偵測器。其餘各列直接比較兩個固定配置。",
        vals,
        "99.167",
    )
    return (
        "<h2>從原始系統到平衡版</h2>"
        + tab(
            ["人框來源", "姿態模型", "人框數", "Pose AP", "相對上一步"],
            [
                ["原始 YOLO", "原始 M04", "10,880", data[0]["AP_B"], "—"],
                ["原始 YOLO", "W6467", "10,880", data[0]["AP_A"], data[0]["delta"]],
                ["平衡版 YOLO", "W6467", "10,639", data[1]["AP_A"], data[1]["delta"]],
            ],
        )
        + render(
            "先固定原始 YOLO 的人框，換成量化後的 MambaPose，AP 減少 0.237。再換成平衡版 YOLO，AP 再減少 0.041。這組差值取決於替換順序，不能直接算成兩個模型各自造成的損失比例。"
        )
        + figure(C + "/deployment.svg", "六個固定配置的配對 Pose AP 差異", svg)
        + render(
            "這六項是事後比較，使用同一批影像索引及相同的評分程式。六個校正區間都包含零。平衡版適用於重視權重容量的情境，目前資料無法證明它與原版等效，或比雙 W8 更準。"
        )
    )


def fold_analysis():
    rec = read(FOLD / "complete.json")
    assert rec["fits"] == 108 and rec["scores.csv"] == sha(FOLD / "scores.csv")
    rows = csv_rows(FOLD / "scores.csv")

    def score(arm, mode, stride="all", split="heldout"):
        values = [
            float(z["px"])
            for z in rows
            if (z["arm"], z["mode"], z["stride"], z["split"])
            == (arm, mode, stride, split)
        ]
        assert len(values) == 3
        return mean(values)

    methods = [("原精簡版", "original", "fixed")]
    for a, title in (("equal", "等權"), ("crop", "裁切加權"), ("shuffle", "錯配加權")):
        for b, txt in (
            ("both", "兩項一起改"),
            ("codes", "只改編碼"),
            ("steps", "只改倍率"),
        ):
            methods.append((title + " · " + txt, a, b))
    lines = [
        [
            title,
            score(a, b, split="train"),
            *[score(a, b, s) for s in ("all", "8", "16", "32")],
        ]
        for title, a, b in methods
    ]
    gain = (1 - score("crop", "codes") / score("original", "fixed")) * 100
    body = "<h2>人框的權重編碼與倍率需要一起訓練嗎？</h2>"
    body += render(
        f"固定碼表時，每個權重先選一個碼表值，再乘上輸出通道的整數倍率。只讓其中一項更新，就能檢查兩者同時訓練有沒有幫助。裁切加權下，**只改編碼**的留出誤差為 {score('crop', 'codes'):.3f} 像素，比未調整的精簡版低 {gain:.2f}%。這個分數量的是與 W8 教師的差距。"
    )
    body += tab(
        ["方法", "訓練", "留出", "步幅 8", "步幅 16", "步幅 32"],
        lines,
        "裁切加權 · 只改編碼",
    )
    body += render(
        "表中數值越小越好。最後三欄只看留出影像。步幅 8 與 32 的裁切加權組在只改編碼時誤差較低，步幅 16 則以只改倍率較低。因此加測按步幅選擇訓練參數的版本。三層仍共用相同的 6 位元格式，部署依舊分成四區。"
    )
    body += disclosure(
        "這 108 組怎麼計算？",
        render(
            "使用原有 256 張 COCO train2017 的固定特徵，按整張影像分 4 折。每折 192 張訓練、64 張留出，每種方法都跑種子 1221、1222、1223。3 種加權 × 3 種可訓練參數 × 3 個種子 × 4 折，共 108 次。每次更新 3 個人框投影層，各跑 8 輪。僅此步驟留出，既有骨幹與校準特徵仍共用。\n\n"
            "每張圖每個步幅保留信心最高的 12 個位置。將四條邊相對 W8 的絕對誤差取平均，依教師人框換算成裁切像素，使用共同的信心權重加總後除以權重總和。各折先合併加權值，再對三個種子平均。只改編碼與只改倍率是各自重新訓練的兩組。"
        ),
    )
    return body


def projection():
    body = "<h2>用人工標註確認人框 AP</h2>"
    body += render(
        "另以完整 256 張訓練影像重訓 12 組人框投影。每個種子再把步幅 8、32 的編碼與步幅 16 的倍率組合，得到另外 3 組。這裡比較的是人框 AP。這 15 組沒有新增串接 Pose AP。"
    )
    if not (PROJ / "scores.csv").is_file():
        return (
            body
            + '<p class="note">15 組參數已備妥。必須先在 5,000 張影像上逐框重現 10 組既有結果，才會採計新配置。</p>'
        )
    assert read(PROJ / "boxes.json")["exact_replays"] == 10
    raw = {z["id"]: z for z in csv_rows(PROJ / "scores.csv")}
    assert len(raw) == 25
    lines = []
    for key, title in [
        ("compact", "原精簡版"),
        ("both", "裁切 · 改兩項"),
        ("codes", "裁切 · 只改編碼"),
        ("steps", "裁切 · 只改倍率"),
        ("equal", "等權 · 只改編碼"),
        ("shuffle", "錯配 · 只改編碼"),
        ("mixed", "裁切 · 按步幅選參數"),
    ]:
        ids = (
            [key]
            if key == "compact"
            else [
                f"roi{s}c" if key == "both" else key + str(s)
                for s in (1221, 1222, 1223)
            ]
        )
        data = [raw[name] for name in ids]
        lines.append(
            [
                title,
                *([None] * 3 if key == "compact" else [row["AP"] for row in data]),
                *[
                    mean(float(row[k]) for row in data)
                    for k in ("AP", "AP75", "AP_M", "AP_L")
                ],
            ]
        )
    body += tab(
        ["訓練設定", "1221", "1222", "1223", "人框 AP", "AP75", "AP 中", "AP 大"],
        lines,
        "原精簡版",
    )
    body += render(
        "固定骨幹、融合區與分類分數，重用實際整數投影的輸入。精簡版及先前 9 組的框、順序與信心都和各自完整推論結果相同。新組使用相同整數公式和官方人框評分，未逐份封裝，也沒有測量部署延遲。"
    )
    if not (PROJ / "effects.json").exists():
        return body + "<p>配對區間尚待完成。</p>"
    result = read(PROJ / "effects.json")
    assert result["scores"] == sha(PROJ / "scores.csv")
    values = [(HEADS[k], v["delta"], *v["ci"]) for k, v in result["contrasts"].items()]
    body += figure(
        Y + "/bbox.svg",
        "五項人框 AP 配對比較",
        forest(
            "凍結倍率後，人框 AP 有提高嗎？",
            "前兩列與最後一列比較參數更新方式。中間兩列固定只改編碼，比較加權方式。",
            values,
            99,
            "人框 AP",
        ),
    )
    outcome = result["contrasts"]["codes-compact"]
    lo, hi = outcome["ci"]
    verdict = (
        "校正區間含零，現階段無法確認能改善人框 AP。"
        if lo <= 0 <= hi
        else (
            "這組固定模型的人框 AP 有提高。"
            if lo > 0
            else "這組固定模型的人框 AP 下降。"
        )
    )
    body += render(
        f"裁切加權且只改編碼相對原精簡版，人框 AP 相差 **{outcome['delta']:+.3f}**，99% 配對區間為 [{lo:+.3f}, {hi:+.3f}]。{verdict} 這批分析是根據前面留出結果追加，不能直接推論關節定位也會改善。"
    )
    paired = result["contrasts"]["codes-equal"]
    body += render(
        f"**把倍率固定後，比較兩種訓練加權。** 裁切加權相對等權為 {paired['delta']:+.4f} 人框 AP，"
        f"99% 配對區間為 [{paired['ci'][0]:+.3f}, {paired['ci'][1]:+.3f}]。三個種子都下降，"
        "區間也完全低於零。等權組曾接受編碼訓練，與未調整的精簡版是不同對照。"
    )
    return body


def geometry():
    if not (GEOMETRY / "verified.json").exists():
        return ""
    info = read(GEOMETRY / "verified.json")
    assert all(
        sha(GEOMETRY / k) == info[k] for k in ("common.csv", "effects.csv", "plan.json")
    )
    plan = read(GEOMETRY / "plan.json")
    assert plan["boxes"] == sha(PROJ / "boxes.json") and plan["code"] == sha(
        ROOT / "label_geometry.py"
    )
    labels = {"codes": "只改編碼", "steps": "只改倍率", "mixed": "按步幅選參數"}
    group = {"medium": "中型", "large": "大型"}
    rows = csv_rows(GEOMETRY / "effects.csv")
    assert len(rows) == 6 and info["profiles"] == 25 and info["common"] == 5816
    values = [
        (
            group[z["area"]] + " · " + labels[z["method"]],
            *[float(z[k]) for k in ("delta_px", "lower", "upper")],
        )
        for z in rows
    ]
    fig = figure(
        Y + "/annotated-boxes.svg",
        "固定同一組人工標註的人物，比較人框邊界誤差",
        forest(
            "貼近教師的預測，人框就會更準嗎？",
            "每個方法與精簡版比較。正值表示人框邊界離人工標註更遠，單位是 192 × 256 裁切圖上的像素。",
            values,
            "99.167",
            "MAE px",
            lower_better=True,
        ),
    )
    item = next(z for z in rows if z["area"] == "large" and z["method"] == "codes")
    return (
        "<h2>用同一批人物檢查邊界偏移</h2>"
        + render(
            f"**事後診斷**　只改編碼時，訓練集留出特徵上的教師誤差變小。換成人工標註後，對 {int(item['common']):,} 名共同命中的大型人物，邊界誤差反而增加 **{float(item['delta_px']):.3f} 個裁切像素**。在這批人物上，更接近教師沒有換來更準的人框。"
        )
        + fig
        + disclosure(
            "如何配對，為什麼只比較 5,816 人？",
            render(
                "使用 COCO val2017 中 6,352 份有關節標註且非群眾框的人物資料。依信心由高至低，以 IoU 至少 0.5 和未使用的標註配對。精簡版、9 組既有 QAT 與 15 組追加投影全部配對成功的共有 5,816 人，其中中型 3,246 人，大型 2,570 人。共同樣本的選法與前面逐組配對不同。\n\n"
                "計算四條人框邊界的平均絕對誤差，用人工標註的寬高換算裁切像素。三種子配對後以影像為單位重抽，6 項比較各用 99.167% 區間。此分析條件是各組都命中同一份人物標註，無法反映未配對者、誤報或漏檢。不同方法也可能以不同偵測框對應到同一人物。"
            ),
        )
    )


def pose_figures():
    results = []
    values = []
    for key, title in r.ARMS.items():
        p = r.MAMBA / "effects" / (key + ".json")
        if p.is_file():
            result = read(p)["contrasts"]["vector"]
            results.append((title, result["seeds"]))
            values.append((title, result["AP"]["difference"], *result["adjusted"]))
    if not results:
        return "", ""
    FIGURES[M + "/effects.svg"] = forest(
        "同格座標監督相對向量監督的效果",
        "每一種監督皆使用三個相同種子，固定低位元設定與同一份偵測人框。",
        values,
        99.375,
    )
    body = figure(M + "/seeds.svg", "三種子內的 Pose AP 差異", sensitivity(results))
    pos = sum(lo > 0 for _, _, lo, hi in values)
    neg = sum(hi < 0 for _, _, lo, hi in values)
    summary = f"已完成 {len(values)} 種監督與向量基準的比較。"
    summary += (
        f"其中 {pos} 種區間完全高於零，{neg} 種完全低於零。"
        if pos or neg
        else "各組 99.375% 校正區間都包含零。"
    )
    if not pos:
        summary += "目前沒有足夠證據支持用新監督取代向量基準。"
    else:
        summary += "高於零的結果仍須在另一批影像及新訓練種子上驗證。"
    return render(summary) + body, summary


def localization():
    if not (OKS / "verified.json").is_file():
        return ""
    rec = read(OKS / "verified.json")
    if any(
        sha(OKS / file) != rec[file]
        for file in ("deltas.csv", "bands.csv", "thresholds.csv")
    ):
        return ""
    assert rec["plan"] == sha(OKS / "plan.json") and read(OKS / "plan.json")[
        "code"
    ] == sha(ROOT / "pose_bands.py")
    lines = [
        (r.ARMS[x["method"]], [float(x[str(k)]) for k in range(50, 100, 5)])
        for x in csv_rows(OKS / "deltas.csv")
    ]
    if not lines:
        return ""
    desc = csv_rows(OKS / "bands.csv")
    by = {(z["method"], z["band"]): z for z in desc}

    def estimate(method, band):
        row = by[method, band]
        return [float(row[k]) for k in ("mean", "low", "high")]

    differences = [
        (r.ARMS[m], *estimate(m, "strict-minus-loose"))
        for m in rec["methods"]
        if m != "vector"
    ]
    overview = figure(
        M + "/oks-thresholds.svg", "依 OKS 門檻拆解姿態精度", thresholds(lines)
    )
    panel = figure(
        M + "/oks-contrast.svg",
        "高門檻與低門檻的增益差",
        forest(
            "高門檻的相對改善有比低門檻大嗎？",
            "先算每個方法減向量基準的 AP 差，再以高門檻組減低門檻組。",
            differences,
            "99.792",
        ),
    )
    n = sum(lo > 0 or hi < 0 for _, _, lo, hi in differences)
    finding = (
        "目前高、低門檻的增益差之校正區間全都涵蓋零，無法認定座標監督會穩定改善嚴格定位。"
        if not n
        else f"有 {n} 種方法的高低門檻差異區間沒有涵蓋零，仍需要在獨立資料上確認。"
    )
    body = "<h2>改善集中在哪些定位門檻？</h2>"
    body += render(
        "**事後探索**　OKS 衡量預測關節與標註有多接近。正式 Pose AP 是 10 個 OKS 門檻的平均。先看過同格座標、關節敏感度、人體尺度和同格 OKS 的分數後，再把 0.50 至 0.70 歸為低門檻，0.75 至 0.95 歸為高門檻。"
    )
    body += overview
    if ("scale", "75–95") in by:
        low = estimate("scale", "50–70")[0]
        high = estimate("scale", "75–95")[0]
        body += render(
            f"人體尺度監督在低門檻平均變化 {low:+.3f} AP，在高門檻平均變化 {high:+.3f} AP。{finding}"
        )
    lines = []
    for row in desc:
        mid, lo, hi = estimate(row["method"], row["band"])
        name = {"50–70": "低門檻", "75–95": "高門檻", "strict-minus-loose": "高減低"}[
            row["band"]
        ]
        lines.append([r.ARMS[row["method"]], name, mid, lo, hi])
    body += disclosure(
        "分組差值與 24 項比較的校正區間",
        panel
        + render(
            f"8 種監督各比較低門檻、高門檻與兩組增益差，共 24 項。每項使用 99.792% 配對區間。"
            f"已從 {rec['models']} 組模型逐張重算，合併兩段分數後，全部 {rec['reconstructed_AP_draws']:,} 筆重抽 AP 均與原始記錄相符。多重比較校正無法消除看過資料再分組的偏差。"
        )
        + tab(["監督", "組別", "平均 AP 差", "下限", "上限"], lines),
    )
    return body


def combined():
    data = csv_rows(r.EXT / "transfer.csv")
    rows = [
        (r.ARMS[x["方法"]], float(x["平均 AP 差"]), float(x["下限"]), float(x["上限"]))
        for x in data
        if x["YOLO"] == "balanced"
    ]
    body = "<h2>換成人框較少的平衡版 YOLO，會改變結論嗎？</h2>"
    body += figure(
        C + "/transfer.svg",
        "換用平衡版偵測器的控制實驗",
        forest(
            "平衡版 YOLO 下的座標監督效果",
            "固定相同的 M04 權重，比較每個種子內的新監督與向量基準。這裡的 M04 採 3/3/3/8。",
            rows,
            97.5,
        ),
    )
    body += render(
        "兩個區間都涵蓋零。同格座標的平均差由精簡版人框的 +0.016 變為 +0.067，仍不能認定更換 YOLO 就能穩定放大效果。"
    )
    if (r.EXT / "crowds-effects.csv").exists():
        rows = [
            x
            for x in csv_rows(r.EXT / "crowds-effects.csv")
            if x["YOLO"] == "compact" and x["方法"] in r.ARMS
        ]
        values = {(x["方法"], x["標註人數"]): x["分層 AP 差"] for x in rows}
        assert len(values) == 32
        body += disclosure(
            "依每張圖的標註人數分層",
            render(
                "固定精簡版 YOLO。以下為各層 Pose AP 相對向量基準的平均差。分層後每組樣本較少，僅作探索。未標註任何人的影像另計誤報，不能計算 AP。"
            )
            + tab(
                ["監督方法", "1 人", "2 至 4 人", "5 人以上"],
                [
                    [name, *[values[key, n] for n in ("1", "2–4", "5+")]]
                    for key, name in r.ARMS.items()
                ],
            ),
        )
    return body


def crossed():
    if not (r.CROSS / "effects.json").exists():
        return ""
    contrasts = read(r.CROSS / "effects.json")["contrasts"]
    values = [(PAIRS[k], v["delta"], *v["ci"]) for k, v in contrasts.items()]
    FIGURES[C + "/factorial.svg"] = forest(
        "兩種監督方法能否彼此增強？",
        "三個種子，每個種子 4 種人框與姿態監督組合，估計兩個主效應和交互作用。",
        values,
        98.75,
    )
    v = contrasts["interaction"]
    lo, hi = v["ci"]
    claim = (
        "區間包含零，無法判定兩個方法會互相增強或抵銷。"
        if lo <= 0 <= hi
        else (
            "在這組固定模型中，裁切加權放大了同格座標的相對增益。"
            if lo > 0
            else "在這組固定模型中，裁切加權降低了同格座標的相對增益。"
        )
    )
    return (
        f"兩項監督同時更換時，串接 Pose AP 相對等權加向量基準相差 {contrasts['combined']['delta']:+.3f}。"
        f"交互作用為 {v['delta']:+.3f} AP，98.75% 校正區間為 [{lo:+.3f}, {hi:+.3f}]。{claim}"
    )


def status(q):
    stage = read(EXTRA / "queue.json") if (EXTRA / "queue.json").exists() else None
    finished = sum(j["status"] == "done" for j in stage["jobs"]) if stage else 0
    phase = {
        "finished": "驗證完成",
        "deadline": "依時限結束",
        "failed": "有步驟未通過",
        "stopped": "已停止",
        "running": "執行中",
    }.get(stage["state"] if stage else "", "等待主實驗結束")
    audit = read(AUDIT / "checks.json")
    text = f"追加佇列 {finished} / 20，{phase}。另完成 108 組留出訓練和 12 組完整資料的人框投影訓練。"
    if stage and stage["state"] == "finished" and not q["active"]:
        reused = sum(x["status"] == "reused" for x in q["jobs"])
        done = sum(x["status"] == "done" for x in q["jobs"])
        text += (
            f"主實驗執行 {done} 步、沿用 {reused} 步。台北時間 12 月 27 日 "
            f"{q['updated'][11:16]} 完成主佇列，{stage['updated'][11:16]} 完成追加佇列。"
        )
    if stage and stage["active"]:
        text += " 目前步驟為 " + stage["active"] + "。"
    body = "<h2>追加驗證與資料核對</h2>" + render(text)
    full = audit["main"] == 164 and audit["followup"] == 20
    detail = (
        "本次結案" if full else "最近一次獨立核對"
    ) + f"由原始配對記錄重算 {audit['unique_pose_evaluations']} 筆 Pose AP。"
    detail += f"已檢查 {audit['pose_contrasts']} 項三種子比較、{audit['deployment_contrasts']} 項固定模型比較及 {audit['rom']['tables']} 張查表。"
    if audit["extra_bbox"]:
        detail += f"另核對 {audit['extra_bbox']} 筆新增人框 AP。"
    body += render(detail + " 筆數包含原版及對照，與模型組合數、QAT 訓練數分開計算。")
    if stage:
        states = {
            "done": "已核對",
            "running": "執行中",
            "failed": "未通過",
            "pending": "未執行",
            "deferred": "因時限略過",
            "stopped": "已停止",
        }
        body += disclosure(
            "追加 20 步的先後與耗時",
            tab(
                ["工作", "狀態", "起始時間", "秒數"],
                [
                    [
                        item["id"],
                        states[item["status"]],
                        item.get("start", "")[5:19].replace("T", " "),
                        item.get("elapsed"),
                    ]
                    for item in stage["jobs"]
                ],
            ),
        )
    return text, body


def findings():
    if (
        not r.deployment()
        or not (r.CROSS / "effects.json").is_file()
        or len(r.pose_effects()) != 8
    ):
        return ""
    arms = r.pose_effects()
    result = max(arms, key=lambda z: z[1])
    xy = read(r.CROSS / "effects.json")["contrasts"]
    scalar = read(r.CROP / "effects.json")["equal"]
    cells = csv_rows(r.CROSS / "scores.csv")

    def ap(y, m):
        return mean(
            float(row["AP"]) for row in cells if row["YOLO"] == y and row["M04"] == m
        )

    code = ""
    if (PROJ / "effects.json").is_file():
        ctrl = read(PROJ / "effects.json")["contrasts"]["codes-equal"]
        code = (
            f"另測只改編碼的版本，裁切加權比等權低 {-ctrl['delta']:.3f} 人框 AP，"
            f"99% 區間為 [{ctrl['ci'][0]:+.3f}, {ctrl['ci'][1]:+.3f}]。這組只驗證人框。"
        )
    assert result[0] == "人體尺度" and all(lo <= 0 <= hi for _, _, (lo, hi) in arms)
    return f"""## 三類實驗怎麼判讀？

| 類別 | 主要結果 | 判讀 |
|---|---|---|
| YOLO | 固定 MambaPose W6467，裁切加權相對等權為 {scalar["delta"]:+.3f} Pose AP。 | 97.5% 區間為 [{scalar["ci"][0]:+.3f}, {scalar["ci"][1]:+.3f}]，增益集中於第三個種子。{code} |
| MambaPose | 固定精簡版 YOLO，3/3/3/8 向量基準為 69.174。{result[0]}監督平均最高，增加 {result[1]:.3f} AP。 | 8 種監督的校正區間都包含零。保留向量監督為低位元研究基準。 |
| 兩者串接 | 低位元交叉實驗中，等權加向量為 {ap("equal", "vector"):.3f}，只換座標為 {ap("equal", "xy"):.3f}，兩者都換為 {ap("crop", "xy"):.3f}。 | 交互作用 {xy["interaction"]["delta"]:+.3f} AP，沒有足夠證據顯示兩種方法能互相增強。 |

**部署建議**　沿用 YOLO 7/4/7/7 與 MambaPose 6/4/6/7。這組使用不同於低位元交叉實驗的配置。25 張表當中，9 張採分塊差值，16 張保留原整數格式。查表節省 31.53%，兩份權重的大小另計。RTX 5090 的原查表影片測速中，雙 W8 為 3.306 FPS，平衡版為 2.165 FPS。容量縮小沒有帶來加速。

**論文重點**　可以報告四區配置的容量與精度取捨、整數查表的無損重播，以及選格與座標誤差分解。將額外 QAT 列為有對照的消融。各區間只描述固定模型下的影像抽樣變異，尚不能推廣到新的訓練資料或硬體。"""


def training_evidence(q):
    """Link completed fits to their own scores and same-seed controls."""
    jobs = {j["id"]: j for j in q["jobs"]}
    scores = {a["id"]: a for a in csv_rows(AUDIT / "AP.csv")}
    yolo = {a["detector"]: a for a in csv_rows(r.CROP / "scores.csv")}
    pose = {a["id"]: a for a in csv_rows(r.MAMBA / "scores.csv")}
    vectors = {int(v["seed"]): k for k, v in pose.items() if v["method"] == "vector"}
    labels = {"equal": "等權", "crop": "裁切尺度", "shuffle": "錯配"}
    rows = []
    for job_id, j in jobs.items():
        if not job_id.startswith(("train-roi", "fit-cr")):
            continue
        trial = job_id.split("-", 1)[1]
        score_job = jobs["score-" + trial]
        if any(x["status"] not in ("done", "reused") for x in (j, score_job)):
            continue
        proof = ROOT / j["outputs"][0]
        meta = read(proof)
        if trial.startswith("roi"):
            model, bits = "YOLO", "6/4/6/7"
            seed, arm = meta["recipe"]["seed"], meta["recipe"]["arm"]
            name = labels[arm]
            key, control = trial + "-w6467", f"roi{seed}e-w6467"
            ap = yolo[trial]["pose_AP"]
            steps = {layer["steps"] for layer in meta["history"].values()}
            assert meta["method"] == trial and len(steps) == 1
            updates, unit = steps.pop(), "每個人框投影層"
        else:
            model, bits = "MambaPose", "3/3/3/8"
            seed, arm = meta["seed"], meta["mode"]
            name = r.ARMS[arm]
            key, control = "compact-" + trial, "compact-" + vectors[seed]
            ap = pose[trial]["AP"]
            updates, unit = (
                meta["diagnostics"]["optimizer_steps"],
                "前三區分組倍率共同更新",
            )
            assert (seed, arm, updates) == (
                int(pose[trial]["seed"]),
                pose[trial]["method"],
                int(pose[trial]["steps"]),
            )
        s, ref = scores[key], scores[control]
        assert (
            float(ap) == float(s["Pose_AP"]) and s["images"] == ref["images"] == "5000"
        )
        rows.append(
            {
                "model": model,
                "method": name,
                "arm": arm,
                "seed": seed,
                "yolo_bits": "6/4/6/6",
                "mamba_bits": bits,
                "train_job": job_id,
                "train_status": j["status"],
                "updates": updates,
                "update_unit": unit,
                "score_job": score_job["id"],
                "score_status": score_job["status"],
                "score_id": key,
                "images": s["images"],
                "boxes": s["boxes"],
                "Pose_AP": ap,
                "control_id": control,
                "control_AP": ref["Pose_AP"],
                "delta_AP": float(ap) - float(ref["Pose_AP"]),
                "training_record_sha256": sha(proof),
            }
        )
    if read(AUDIT / "checks.json")["main"] == 164:
        assert len(rows) == 33 and {(v["arm"], v["seed"]) for v in rows} == {
            (arm, seed) for arm in (*labels, *r.ARMS) for seed in (1221, 1222, 1223)
        }
    return rows


def training_panel(rows):
    if len(rows) != 33:
        return ""
    return disclosure(
        "33 組正式 QAT 的訓練來源、對照與串接 Pose AP",
        render(
            "主佇列沿用 9 組 YOLO 訓練，重新評分其中 8 組，另 1 組沿用既有評分。"
            "24 組 MambaPose 均在主佇列完成訓練與評分。訓練來源和評分來源分開計算。"
            "YOLO 固定 MambaPose 6/4/6/7，與同種子的等權組比較。"
            "MambaPose 3/3/3/8 固定精簡版 YOLO，與同種子的向量組比較。"
            "兩類實驗的 AP 無法直接相減。"
        )
        + tab(
            ["模型", "方法", "種子", "訓練", "評分", "串接 AP", "對照 AP", "差值"],
            [
                [
                    v["model"],
                    v["method"],
                    v["seed"],
                    "沿用" if v["train_status"] == "reused" else "新訓練",
                    "沿用" if v["score_status"] == "reused" else "新評分",
                    v["Pose_AP"],
                    v["control_AP"],
                    f"{v['delta_AP']:+.3f}",
                ]
                for v in rows
            ],
            table_id="qat-trials",
        ),
    )


def seed_sensitivity():
    """Describe dependence on one seed without inventing independent test data."""
    effects = {
        (r["family"], r["comparison"]): r for r in csv_rows(AUDIT / "effects.csv")
    }
    seeds = ("1221", "1222", "1223")
    if len(effects) != 17:
        return ""

    def pair(key, omitted):
        return mean(float(effects[key][s]) for s in seeds if s != omitted)

    comparisons = {
        ("YOLO", "crop-equal"): "YOLO 裁切加權相對等權",
        ("MambaPose", "scale"): "MambaPose 人體尺度相對向量",
        ("cross", "combined"): "兩項監督一起更換",
        ("cross", "interaction"): "兩項監督交互作用",
    }
    lines = [
        "| 串接 Pose AP 差 | 不含 1221 | 不含 1222 | 不含 1223 | 全部種子 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in comparisons.items():
        values = [pair(key, s) for s in seeds] + [float(effects[key]["mean"])]
        lines.append(
            "| " + label + " | " + " | ".join(f"{v:+.4f}" for v in values) + " |"
        )
    arms = [("MambaPose", k) for k in r.ARMS]
    winners = [max(arms, key=lambda k: pair(k, s))[1] for s in seeds]
    ranked = "、".join(r.ARMS[k] for k in winners)
    assert winners == ["scale", "high", "scale"]
    return (
        "依序拿掉一個訓練種子，將另外兩次的配對 AP 差取平均。這是事後敏感度檢查，三次計算共用同一批驗證影像。\n\n"
        + "\n".join(lines)
        + "\n\n不含 1223 時，YOLO 裁切加權相對等權的平均增益接近零。MambaPose 人體尺度在三次計算中都高於向量基準。"
        f"但用剩餘兩個種子從 8 種監督中選擇時，依序排名第一的是{ranked}。"
        "因此可將人體尺度列為後續驗證候選，仍無法確認它優於其他方法。"
    )


def bundle(q, summary, pose, cross, trials):
    """Save the same three-way evidence archive both inside the HTML and beside the audit."""
    sources = {
        Y: {
            "history": (r.Y, "baseball.csv data.csv fusion.csv targets.csv"),
            "roi": (r.CROP, "scores.csv geometry.csv paths.csv effects.json plan.json"),
            "folds": (FOLD, "plan.json complete.json scores.csv folds.csv"),
            "geometry": (GEOMETRY, "plan.json verified.json effects.csv common.csv"),
            "projection": (
                PROJ,
                "plan.json trained.json train.csv features.json boxes.json scores.csv effects.json",
            ),
        },
        M: {
            "history": (r.M, "data.csv joints.csv methods.csv seeds.csv"),
            "coordinate": (r.MAMBA, "scores.csv joints.csv epochs.csv"),
            "oks": (OKS, "plan.json verified.json thresholds.csv deltas.csv bands.csv"),
        },
        C: {
            "history": (r.S, "budgets.csv data.csv frontier.csv models.csv"),
            "innovation": (r.I, "controls.csv data.csv gains.csv plan.csv"),
            "lut": (
                r.LUT,
                "s16-timing.json m04-timing.json s16-deployment.json m04-deployment.json",
            ),
            "transfer": (
                r.EXT,
                "transfer.csv transfer-scores.csv crowds.csv crowds-effects.csv",
            ),
            "models": (r.DATA, "system-baseball.csv heads.csv tables.csv"),
            "deployment": (ROUTE, "scores.csv plan.json checked.json"),
            "delta": (r.DEPLOYMENT, "plan.json verified.json"),
            "video": (r.EXT / "stream", "timing.csv"),
            "cross": (r.CROSS, "scores.csv plan.json effects.json"),
            "supplement": (EXTRA, "plan.json queue.json"),
            "checks": (AUDIT, "checks.json AP.csv effects.csv"),
        },
    }
    payload = io.BytesIO()
    done = sum(x["status"] in ("done", "reused") for x in q["jobs"])
    with zipfile.ZipFile(
        payload, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for unit, groups in sources.items():
            for study, (base, names) in groups.items():
                for file in names.split():
                    if (base / file).is_file():
                        z.write(base / file, f"{unit}/{study}/{file}")
        for key in r.ARMS:
            path = r.MAMBA / "effects" / (key + ".json")
            if path.is_file():
                z.write(path, M + "/effects/" + path.name)
        for dest, svg in FIGURES.items():
            z.writestr(dest, svg)
        for v in (
            "followup",
            "deployment_path",
            "check_crop",
            "projection_study",
            "close_report",
            "verify_studies",
            "pose_bands",
            "label_geometry",
            "study_plots",
            "study_pdf",
        ):
            z.write(ROOT / (v + ".py"), C + "/scripts/" + v + ".py")
        z.writestr(
            C + "/checks/jobs.csv",
            "\ufeffid,status\n"
            + "".join(f"{j['id']},{j['status']}\n" for j in q["jobs"]),
        )
        if trials:
            table = io.StringIO(newline="")
            writer = csv.DictWriter(table, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)
            payload_csv = "\ufeff" + table.getvalue()
            save_text(AUDIT / "QAT.csv", payload_csv)
            z.writestr(C + "/checks/QAT.csv", payload_csv)
        z.writestr(
            "README.md",
            f"""# 量化實驗數值與圖表

system 6080a77，COCO val2017 共 5,000 張，人物門檻 0.25，B1、Joint4。主實驗完成或沿用 {done} / 164 步。{summary}

{findings()}

## 01-YOLO

roi 記錄完整人框與串接評分。folds 是 256 張訓練圖的 4 折特徵實驗，px 為相對 W8 的信心加權邊界誤差。projection 單獨記錄投影人框 AP。geometry 使用 25 種配置都命中的 5,816 份標註，以 label_geometry.py 在 CPU 比較邊界誤差。這些指標不能互相替代。

## 02-MambaPose

coordinate 中的 scores.csv 區分人工框與串接分數，joints.csv 列出 17 個關節，epochs.csv 保留每次訓練的目標值。oks 是事後按 OKS 門檻分解 AP 的分析，以 pose_bands.py 在 CPU 重算。{pose}

## 03-Combined

models 收錄原始系統及 68 個整數組合。deployment 固定替換順序，以 6 個比較重抽 10,000 次，區間只涵蓋影像抽樣的不確定性。delta 是部署版查表核對。transfer 是跨偵測器與人數分層。cross 為兩個方法的 2 × 2 比較。{cross}

## 單次訓練對結果的影響

{seed_sensitivity()}

## 如何核對

先讀 03-Combined/checks/QAT.csv。每一列對應一組正式訓練及串接評分，train_status 與 score_status 分別記錄本次執行（done）或沿用（reused）。9 組 YOLO 訓練均沿用，其中 8 組重新評分。24 組 MambaPose 均在主佇列訓練與評分。兩者各自與同種子的等權組或向量組比較。更新次數的單位列在 update_unit。人框投影的 108 組留出及 12 組完整資料訓練另外統計。

coordinate/scores.csv 保留原始資料。new_training 是早期對照實驗的欄位，24 組 cr 開頭的座標監督實驗在此欄為空。請依 QAT.csv 的 train_job 對照 jobs.csv，並用 score_id 及 control_id 對照 AP.csv。

checks/AP.csv 列出由原始配對檔重算的 Pose AP 與來源摘要。checks/effects.csv 是逐種子差值、平均差和校正區間。checks/jobs.csv 及 supplement/queue.json 對照原本與追加的工作。空白或尚未產生的資料不當作零。圖表為可放大的 SVG，CSV 保留原始數值。

history 保存早期實驗，models/system-baseball.csv 是補齊球類評分後的 68 組比較，innovation 收錄方法消融。SHA256SUMS 供核對所有檔案。

scripts 收錄這次追加的程式。使用既有 1226 版的實驗工作區與原始資料，將 Python 檔放入 .work/quantize，再從該目錄執行。以 YOLO 環境執行 check_crop.py 和 projection_study.py train，並設 CUDA_VISIBLE_DEVICES 為空字串。以 MambaPose 環境及相同 CPU 設定執行 deployment_path.py、pose_bands.py、verify_studies.py、close_report.py。followup.py 保存當時的一次性 20 步順序和截止時間，原始程序已設時間上限。這個資料包未包含資料集、模型權重、訓練特徵和完整工作區。

如需單獨重建 5 頁摘要，請將 03-Combined/scripts/study_pdf.py 與下載的 quantize-study.zip 放在同一目錄，在具備 Cairo、Pango、librsvg 和 Noto Sans CJK TC 字型的 Linux 環境執行 python3 -B study_pdf.py。程式會先核對資料包內的檔案摘要，接著在同一目錄產生 summary.pdf。
""",
        )
        z.writestr(
            "SHA256SUMS",
            "".join(
                f"{hashlib.sha256(z.read(f)).hexdigest()}  {f}\n"
                for f in sorted(z.namelist())
            ),
        )
    raw = payload.getvalue()
    dest = AUDIT / "study.zip"
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(raw)
    temp.replace(dest)
    link = (
        f'<p><a download="quantize-study.zip" href="data:application/zip;base64,{base64.b64encode(raw).decode()}">'
        f"下載三類實驗資料與向量圖表（ZIP，{len(raw) / 1024:.0f} KiB）</a></p>"
    )
    pdf = AUDIT / "summary.pdf"
    if pdf.is_file():
        data = base64.b64encode(pdf.read_bytes()).decode()
        link = (
            f'<p><a download="quantize-summary.pdf" href="data:application/pdf;base64,{data}">'
            "<strong>下載 5 頁實驗摘要（PDF）</strong></a></p>" + link
        )
    return link


def insert(html, at, fragment):
    if html.count(at) != 1:
        raise ValueError(("Missing or repeated report section", at))
    return html.replace(at, fragment + at, 1)


def main():
    q = read(W / "04-main/queue.json")
    status_text, detail = status(q)
    panel, memo = pose_figures()
    panel += localization()
    cross = crossed()
    path = path_analysis()
    transfer = combined()
    yolo = fold_analysis() + projection() + geometry()
    roi = read(r.CROP / "effects.json")
    FIGURES[Y + "/roi.svg"] = forest(
        "裁切尺度加權的串接效果",
        "固定 W6467，檢查 3 個種子中裁切尺度相對兩種對照的 Pose AP 差。",
        [
            (label, roi[k]["delta"], *roi[k]["ci"])
            for k, label in [
                ("equal", "裁切尺度 − 等權"),
                ("shuffle", "裁切尺度 − 錯配"),
            ]
        ],
        97.5,
    )
    trials = training_evidence(q)
    detail += training_panel(trials)
    download = bundle(q, status_text, memo, cross, trials)
    notes = r.NOTES.copy()
    if len(r.pose_effects()) == 8:
        notes[0] += "\n\n" + memo + " " + cross
        notes[8] = notes[8].replace("這個診斷有量測結果，對應的新方法仍在驗證。", memo)
    if cross:
        notes[6] = re.sub(
            "本輪仍未驗證完整 LSQ.*",
            cross
            + " 本輪尚缺完整 LSQ 的等預算聯合訓練、獨立資料集泛化及融合查表硬體成本。",
            notes[6],
        )
    if r.deployment():
        notes[7] += "\n\n" + r.deployment_note()

    def save(pathname, view):
        view = insert(
            view,
            "<h2>哪個版本適合使用？</h2>",
            '<p class="note">'
            + escape(status_text)
            + "</p>"
            + download
            + render(findings()),
        )
        view = insert(view, "<h2>先前的量化與球類實驗</h2>", yolo)
        view = insert(view, "<h2>從狀態飽和到低位元 QAT</h2>", panel)
        view = insert(view, '<div class="filters">', path)
        view = insert(view, "<h2>人框與關節的兩種訓練方法能一起用嗎？</h2>", transfer)
        view = insert(view, "<h2>壓縮後，影片推論有加快嗎？</h2>", render(cross))
        view = insert(
            view,
            "<h2>論文草稿</h2>",
            disclosure("少看一個訓練種子，結論會改變嗎？", render(seed_sensitivity()))
            + render(
                "**本輪驗證結論**　" + memo + " " + cross + " " + r.deployment_note()
            ),
        )
        view = insert(view, "<details><summary>全部工作與相依順序</summary>", detail)
        if len(r.pose_effects()) == 8:
            view = view.replace("以配對結果為準", escape(memo)).replace(
                "新方法完成配對比較後才判讀效果。",
                "主實驗有 9 組 YOLO 和 24 組 MambaPose 正式 QAT。",
            )
            view = view.replace(
                "未完成方法的主張仍須依完整配對結果修訂。",
                "同一份驗證集曾用於比較多個方法，泛化能力仍需額外資料檢驗。",
            )
        if cross:
            view = view.replace(
                "未完成的評分不預填數字。", "追加比較另列於兩者串接分頁。"
            )
        if pathname != ROOT / "index.html":
            raise ValueError(pathname)
        save_text(pathname, view)

    with patch.object(r, "NOTES", notes), patch.object(r, "save_text", save):
        r.main()
    print(status_text, memo, cross)


if __name__ == "__main__":
    main()
