"""Read audited 06 outputs into one paper report, keeping incomplete experiments distinct."""

import argparse
import os
import statistics as st
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .overview_book import INTRO, export
from .protocol import ROOT, read, sha
from .results_paired import OUTPUT
from .site_plan import ARMS, PREVIOUS, SEEDS, SITE, training, validate
from .site_results import rows as trial_rows
from .system_catalog import rows, save_text, write_csv
from .system_eval import BASE, HERE

PICKS = [
    ("最高整數 AP", "w8-w6467"),
    ("影片平衡版", "balanced-w6467"),
    ("影片精簡版", "compact-w6467"),
    ("19 MB 內候選", "ygate-mvector"),
    ("3 位元向量訓練", "compact-vector"),
    ("最小檔案", "yfour-mchoice"),
]
METHODS = {
    "YOLO": [
        ("W4", "ynw4"),
        ("LSQ4", "ynlsq4"),
        ("SD4", "ynsd4"),
        ("LSSD4", "ynlssd4"),
        ("F4", "ynf4"),
        ("J4", "yj4"),
        ("H4", "yh4"),
        ("N4", "yn4"),
        ("L4", "yl4"),
        ("T4", "compact"),
    ],
    "MambaPose": [
        ("W4", "uniform4"),
        ("LSQ4", "lsq4"),
        ("SD4", "msd4"),
        ("LSSD4", "mlssd4"),
        ("F4", "feature4"),
        ("J4", "mj4"),
        ("H4", "mh4"),
        ("N4", "mn4"),
        ("B4", "mb4"),
        ("T4", "table4"),
    ],
}


def check(v, *msg):
    if not v:
        raise ValueError(msg)


def system_data(trials):
    data = {r["組合 ID"]: r for r in rows(PREVIOUS / "all-system.csv")}
    check(len(data) == 56, "Unexpected previous runs")
    for v in trials:
        n = "compact-" + v["id"]
        if n in data:
            check(v["AP"] == float(data[n]["Pose AP"]), n)
            continue
        if "AP" not in v:
            continue
        data[n] = {
            **data["compact-vector"],
            "組合 ID": n,
            "階段": "第四輪・3 位元",
            "MambaPose": v["id"],
            "M04 配置": v["key"],
            "分數證據": str((HERE / "scores" / n / "proof.json").relative_to(ROOT)),
            "Pose AP": v["AP"],
        }
    runs = {}
    base = (
        read(HERE / "scores/w8-w8/proof.json")["bytes"]
        + read(HERE / "detections/w8/proof.json")["bytes"]
    )
    target = read(HERE / "reference.json")["scores"]["AP"]
    detector = {}
    sources = sha(HERE / "sources.json")
    for name, r in data.items():
        path = ROOT / r["分數證據"]
        proof = read(path)
        s = proof["scores"]
        f = HERE / "scores" / name
        matches = sha(f / (BASE + "-matches.npz"))
        check(
            proof["source"] == sources
            and s["images"] == 5000
            and s["box_threshold"] == 0.25
            and s["AP"] == float(r["Pose AP"]),
            name,
        )
        info = read(f / (BASE + "-scores.json"))
        check(matches == info["matches_sha"] and info["result"] == s, name, "metric")
        y = r["YOLO"]
        size = None
        if name != "reference":
            if y not in detector:
                det = read(HERE / "detections" / y / "proof.json")
                check(
                    det["source"] == sources
                    and det["with_fp_opcode"] == 0
                    and det["batch"] == 1
                    and det["threshold"] == 0.25,
                    y,
                )
                detector[y] = det
            d = detector[y]
            check(
                proof["s16"] == y
                and proof["m04"] == r["MambaPose"]
                and proof["batch"] == 1
                and proof["joint_group"] == 4
                and proof["with_fp_opcode"] == 0,
                name,
                "integer",
            )
            check(
                proof["inputs"] == sha(HERE / "crops" / y / "proof.json")
                and s["boxes"] == d["boxes"]
                and proof["matches"] == matches
                and proof["outputs"] == sha(f / "outputs.npz") == info["source_sha"],
                name,
                "crops",
            )
            size = proof["bytes"] + d["bytes"]
        runs[name] = {
            **s,
            "id": name,
            "bytes": size,
            "saving": 100 * (1 - size / base) if size else None,
            "mb": size / 1e6 if size else None,
            "dAP": s["AP"] - target,
            "s16": y,
            "m04": r["MambaPose"],
            "row": r,
            "match": matches,
            "ball": [
                float(r[k]) if r[k] else None
                for k in ("BBAT 球 AP", "BBAT 球棒 AP", "MLB 球 F1")
            ],
            "person": float(r["人框 AP"]) if r["人框 AP"] else None,
        }
    return dict(sorted(runs.items(), key=lambda x: (x[0] != "reference", -x[1]["AP"])))


def build():
    from .queue import stamp

    validate()
    trials = list(trial_rows())
    q = read(SITE / "queue.json")
    runs = system_data(trials)
    stages = {n: read(PREVIOUS / (n + ".json")) for n in ("Y", "M", "transfer")}
    for d in stages.values():
        check(d["plan"] == sha(PREVIOUS / "plan.json"), "plan")
        for p in d["profiles"].values():
            r = runs[p["name"]]
            check(
                p["AP"] == r["AP"]
                and p["match"] == r["match"]
                and p["bytes"] == r["bytes"],
                p,
            )
    supplemental = read(OUTPUT / "paired.json")
    diagnosis = read(SITE / "diagnostic_effects.json")
    check(diagnosis["input"] == sha(SITE / "diagnostics/coco.json"), "diagnostics")
    diagnostic = read(SITE / "diagnostics/coco.json")["models"]
    for model in ("parent", "vector"):
        check(
            diagnostic[model]["scores"]["original"]
            == read(HERE / "scores" / ("compact-" + model) / "proof.json")["scores"],
            model,
        )
        for arm in ("site", "regression"):
            check(
                supplemental["matches"][model + "-" + arm]
                == sha(
                    SITE
                    / "diagnostics/coco"
                    / (model + "-" + arm)
                    / (BASE + "-matches.npz")
                ),
                arm,
            )
    for phase in ("Y", "M"):
        for name in ("J4", "T4"):
            p = stages[phase]["profiles"][name]
            check(p["match"] == supplemental["matches"][p["name"]], "contrast")
    tables = {}
    intro = {}

    def tab(title, caption, cols, items):
        items = list(items)
        hdr = cols.split("|")
        check(all(len(r) == len(hdr) for r in items), title)
        tables[title] = {"headers": hdr, "rows": items}
        intro[title] = caption

    tab(
        "完整串接",
        "固定 COCO val2017 的 5,000 張。原版另列。容量以雙 W8 為基準，查表壓縮只保留舊結果，欄位留白表示缺少同條件評估。",
        "組合 ID|Pose AP|差原版|姿態 F1|手腕 PCK|QMS MB|省下 %|人框 AP|球 AP|球棒 AP|MLB 球 F1|人框數|YOLO 位元|M04 位元|YOLO 配置|M04 配置|輪次|狀態|分數證據|配對檔 SHA256",
        (
            [
                n,
                r["AP"],
                r["dAP"],
                r["F1"],
                r["wrists"],
                r["mb"],
                r["saving"],
                r["person"],
                *r["ball"],
                r["boxes"],
                *[
                    r["row"][k]
                    for k in (
                        "S16 位元",
                        "M04 位元",
                        "S16 配置",
                        "M04 配置",
                        "階段",
                        "狀態",
                        "分數證據",
                    )
                ],
                r["match"],
            ]
            for n, r in runs.items()
        ),
    )
    tab(
        "YOLO",
        "固定 M04 為 6／4／6／7。只換 S16 融合區，球類為 BBAT AP 與 MLB 球 F1。LSQ4 為本地尺度擬合。",
        "融合區|人框 AP|球 AP|球棒 AP|MLB 球 F1|Pose AP|姿態 F1|QMS MB|組合 ID",
        (
            [method, r["person"], *r["ball"], r["AP"], r["F1"], r["mb"], r["id"]]
            for method, y in METHODS["YOLO"]
            for r in [runs[y + "-w6467"]]
        ),
    )
    motion = stages["M"]["profiles"].copy()
    previous_motion = {v["m04"]: v for v in rows(SITE.parent / "m04.csv")}
    for method, m in METHODS["MambaPose"]:
        if method in motion:
            continue
        earlier = previous_motion[m]
        check(
            float(earlier["AP"]) == runs["compact-" + m]["AP"]
            and int(earlier["joints"]) == 10750 * 17,
            m,
        )
        motion[method] = {
            "different_pct": float(earlier["cell_disagreement_pct"]),
            "median_px": float(earlier["median_px"]),
            "p90_px": float(earlier["p90_px"]),
        }
    tab(
        "MambaPose",
        "固定精簡 YOLO 的 10,750 個人框。只換 M04 前三區，讀出維持 W8。座標差以 W8 為參考，單位為裁切像素。",
        "前三區|Pose AP|姿態 F1|手腕 PCK|QMS MB|與 W8 選格不同 %|座標差中位數|座標差 P90|組合 ID",
        (
            [
                method,
                r["AP"],
                r["F1"],
                r["wrists"],
                r["mb"],
                *[
                    motion.get(method, {}).get(k)
                    for k in ("different_pct", "median_px", "p90_px")
                ],
                r["id"],
            ]
            for method, m in METHODS["MambaPose"]
            for r in [runs["compact-" + m]]
        ),
    )
    estimates = []
    for code, title in (("Y", "YOLO"), ("M", "MambaPose"), ("transfer", "更換偵測器")):
        for term, metrics in stages[code]["effects"].items():
            v = metrics["AP"]
            estimates.append(
                [
                    title,
                    term,
                    v["difference"],
                    *v["CI95"],
                    *v.get("CI98.75", [None, None]),
                    10000,
                ]
            )
        if code != "transfer":
            v = supplemental["contrasts"][code]
            estimates.append(
                [
                    title,
                    "T4 − J4，追加",
                    v["difference"],
                    *v["CI95"],
                    None,
                    None,
                    v["draws"],
                ]
            )
    for r in rows(SITE.parent / "effects.csv"):
        if r["comparison"] not in ("M_QAT3", "M_QAT4"):
            check(
                abs(runs[r["first"]]["AP"] - runs[r["second"]]["AP"] - float(r["pose"]))
                < 1e-8,
                r["comparison"],
            )
            name = {"Y": "YOLO", "M": "MambaPose", "S": "串接"}[r["comparison"][0]]
            estimates.append(
                [
                    name,
                    r["first"] + " − " + r["second"],
                    *[float(r[k]) for k in ("pose", "pose_lo", "pose_hi")],
                    None,
                    None,
                    1000,
                ]
            )
    transfer = []
    for b, pre, post in [(3, "parent", "vector"), (4, "mstart", "mvector")]:
        for y, title in [("compact", "精簡版"), ("balanced", "平衡版")]:
            v = stages["transfer"]["effects"][f"{b} 位元 QAT，{title} YOLO"]["AP"]
            a, z = (runs[y + "-" + m] for m in (pre, post))
            check(abs(z["AP"] - a["AP"] - v["difference"]) < 1e-8, "transfer")
            transfer.append(
                [
                    str(b) + " 位元",
                    title,
                    a["AP"],
                    z["AP"],
                    v["difference"],
                    *v["CI95"],
                    a["wrists"],
                    z["wrists"],
                    a["id"],
                    z["id"],
                ]
            )
    tab(
        "QAT 轉移",
        "每列固定另一個模型，改變倍率訓練與否。兩種位元使用的 Transformer 起點不同。",
        "前三區|YOLO|訓練前 AP|訓練後 AP|AP 差|95% 下限|95% 上限|訓練前手腕|訓練後手腕|原組合|新組合",
        transfer,
    )

    tests = []
    arms = ["original", "site", "regression", "both"]
    for split, title in [("dev", "開發"), ("confirmation", "確認"), ("coco", "COCO")]:
        models = read(SITE / "diagnostics" / (split + ".json"))["models"]
        for model, name in [("parent", "訓練前"), ("vector", "向量訓練後")]:
            scores = [models[model]["scores"][k]["AP"] for k in arms]
            tests.append([title, name, *scores, scores[2] - scores[1]])
            if split != "coco":
                continue
            for code, action in zip(
                arms[1:] + ["interaction"],
                ["只換選格", "只換回歸", "都換", "交互作用"],
                strict=True,
            ):
                v = diagnosis["effects"][model][code]
                estimates.append(
                    [name, action, v["AP"], *v["CI95"], None, None, diagnosis["draws"]]
                )
            v = supplemental["contrasts"][model]
            check(abs(scores[2] - scores[1] - v["difference"]) < 1e-8, model)
            estimates.append(
                [
                    name,
                    "只換回歸 − 只換選格",
                    v["difference"],
                    *v["CI95"],
                    None,
                    None,
                    v["draws"],
                ]
            )
    tab(
        "配對差異",
        "四個主要效果列 98.75% 多重比較校正區間。其餘 95% 區間均屬探索性分析。選格和回歸為固定信心後的 COCO 診斷。",
        "模型|比較|AP 差|95% 下限|95% 上限|98.75% 下限|98.75% 上限|配對重抽次數",
        estimates,
    )
    tab(
        "選格診斷",
        "固定信心，只替換 W8 的格子或該格的預測座標。開發與確認採標註框，COCO 採精簡版 YOLO。此為診斷用途。",
        "資料|3 位元模型|原本 AP|只換選格|只換回歸|兩者都換|回歸與選格 AP 差",
        tests,
    )
    tab(
        "三種子訓練",
        "各組共用同種子的訓練資料與選輪方式。開發與確認使用標註人框。COCO 欄只列已完成的 YOLO 串接。",
        "種子|方法|更新樣本|選輪樣本|步數|保留輪次|開發 AP|確認 AP|COCO AP|姿態 F1|手腕 PCK|M04 bytes|組合 ID|M04 配置|M04 SHA256",
        (
            [
                r["seed"],
                ARMS[r["method"]],
                *[
                    r.get(k)
                    for k in (
                        "fit",
                        "check",
                        "steps",
                        "epoch",
                        "dev",
                        "confirmation",
                        "AP",
                        "F1",
                        "wrists",
                        "m04_bytes",
                    )
                ],
                "compact-" + r["id"],
                r["key"],
                r.get("qms"),
            ]
            for r in trials
        ),
    )
    tab(
        "訓練曲線",
        "第 0 輪為訓練前。選輪採相同向量目標，COCO 串接 AP 不參與選輪。",
        "種子|方法|輪次|目標值|選格變動 %|保留",
        (
            [
                r["seed"],
                ARMS[r["method"]],
                e["epoch"],
                e["objective"],
                100 * e["switch_fraction"],
                "是" if e["epoch"] == r["epoch"] else "",
            ]
            for r in trials
            for e in read(training(r["seed"], r["method"]))["diagnostics"]["epochs"]
        ),
    )
    means = []
    for method, name in ARMS.items():
        sub = [v for v in trials if v["method"] == method]
        check([v["seed"] for v in sub] == list(SEEDS), method)
        line = [name]
        for metric in ("dev", "confirmation", "AP"):
            col = [v[metric] for v in sub if metric in v]
            line.extend(
                [st.mean(col), st.stdev(col)]
                if len(col) == len(SEEDS)
                else [None, None]
            )
        means.append(line + [len(col)])
    tab(
        "三種子平均",
        "僅在同一方法的 3 組皆已完成時才報平均及樣本標準差。最後一欄為正式串接已完成的種子數。",
        "方法|開發 AP|開發 SD|確認 AP|確認 SD|COCO AP|COCO SD|已完成種子",
        means,
    )
    final = read(SITE / "effects.json") if (SITE / "effects.json").is_file() else None
    if final:
        check(
            final["plan"] == sha(SITE / "plan.json")
            and {t["id"]: t["matches"] for t in final["models"]}
            == {t["id"]: t["matches"] for t in trials},
            "final",
        )
        tab(
            "新方法對照",
            "以回歸座標距離減各對照。同一種子內配對，10,000 次逐圖重抽。區間只反映影像抽樣變異。",
            "對照|1221|1222|1223|平均 AP 差|種子 SD|98.75% 下限|98.75% 上限",
            (
                [
                    ARMS[k],
                    *v["seeds"],
                    v["AP"]["difference"],
                    v["seed_sd"],
                    *v["AP"]["CI98.75"],
                ]
                for k, v in final["effects"].items()
            ),
        )
    video = read(PREVIOUS / "video.json")
    footage = []
    for name, title in [("balanced", "平衡版"), ("compact", "精簡版")]:
        d = video["models"][name]
        for key, cat in [
            ("persons", "人／手腕"),
            ("bats", "球棒／端點"),
            ("balls", "球"),
        ]:
            g = d["agreement"][key]
            delta = d["difference"].get(key, {})
            footage.append(
                [
                    title,
                    cat,
                    *[
                        g[k]
                        for k in (
                            "reference",
                            "predicted",
                            "paired",
                            "agreement_F1",
                            "mean_matched_IoU",
                        )
                    ],
                    delta.get("median"),
                    delta.get("p90"),
                    *[
                        d["moving"][k] if key == "balls" else None
                        for k in ("hits", "top1")
                    ],
                ]
            )
    orig = video["original_moving"]
    tab(
        "影片",
        f"單一影片 294 幀，對照原版輸出，配對門檻 IoU 0.5。移動球目視區間 33 幀，原版找到 {orig['hits']} 幀，最高分選對 {orig['top1']} 幀。",
        "設定|類別|原版框|量化框|配對框|一致 F1|平均 IoU|中位數 px|P90 px|找到球|最高分選對",
        footage,
    )
    old = {
        v["組合 ID"]: v for v in rows(SITE.parent.parent / "overview/csv/system.csv")
    }
    picks = []
    for title, code in [("原版", "reference"), ("雙 W8", "w8-w8"), *PICKS]:
        x = runs[code]
        check(float(old[code]["Pose AP"]) == x["AP"], code)
        limits = [
            float(old[code][k]) if old[code][k] else None for k in ("差下限", "差上限")
        ]
        picks.append(
            [
                title,
                x["AP"],
                x["dAP"],
                *limits,
                x["F1"],
                x["mb"],
                x["saving"],
                x["row"]["S16 位元"],
                x["row"]["M04 位元"],
                code,
            ]
        )
    tab(
        "代表配置",
        "逐圖配對重抽 1,000 次，對原版 Pose AP 的探索性 95% 區間。容量節省相對雙 W8。差值用未四捨五入的分數計算。",
        "用途|Pose AP|差原版|95% 下限|95% 上限|姿態 F1|QMS MB|省下 %|YOLO 位元|M04 位元|組合 ID",
        picks,
    )
    tab(
        "改選格與同格",
        "每次僅將對應組別的座標由訓練前換為訓練後。兩組各抽 23,328 個關節，固定訓練前信心。與只換 W8 選格的診斷分開解讀。",
        "配對種子|各組數量|改選格 AP|同格 AP|AP 差|95% 下限|95% 上限",
        (
            [
                int(r["seed"]),
                int(r["each_n"]),
                *[
                    float(r[k])
                    for k in ("switch_AP", "stay_AP", "delta", "delta_lo", "delta_hi")
                ],
            ]
            for r in rows(SITE.parent / "cell_change/matched/effects.csv")
        ),
    )
    archive = read(SITE.parent.parent / "overview/tables.json")
    for name in (
        "逐區比較",
        "人框校準",
        "倍率訓練",
        "查表儲存",
        "查表敏感度",
        "固定原框",
        "固定外框",
        "歷史成績",
        "來源索引",
    ):
        title = "前期" + name
        tables[title] = archive[name]
        intro[title] = "前兩輪存檔。" + INTRO[name]
    return {
        "tables": tables,
        "intro": intro,
        "runs": runs,
        "q": q,
        "final": final,
        "video": video,
        "stamp": stamp()[:16].replace("T", " "),
        "total": len(runs) - 1,
        "completed": sum("AP" in t for t in trials),
    }


def ci(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "—"


def pages(data):
    from .results_layout import Page

    t = {k: v["rows"] for k, v in data["tables"].items()}
    n, done = data["total"], data["completed"]
    q = data["q"]
    completed = sum(q["counts"].get(k, 0) for k in ("reused", "done"))
    p = Page(
        "兩個模型一起量化後，還保留多少精度？",
        f"原版 Pose AP 70.941　／　已驗證 {n} 組整數串接　／　COCO val2017 共 5,000 張",
    )
    p.heading("建議先試平衡版，兩份模型共 22.813 MB")
    p.text(
        "平衡版的 Pose AP 為 70.663，距原版 0.278 分，比雙 W8 節省 26.7% 容量。若優先考慮精度，可用全 W8 的 YOLO 搭配相同的 MambaPose。這樣多用 4.548 MB，實測高 0.072 AP。"
    )
    p.table(
        "配置|YOLO|M04|Pose AP|差原版|姿態 F1|MB|省下 %",
        [21, 13, 13, 11, 11, 11, 10, 10],
        [[v[0], v[8], v[9], v[1], v[2], v[5], v[6], v[7]] for v in t["代表配置"]],
        emphasis="影片平衡版",
    )
    p.text(
        "YOLO 依序為骨幹、特徵融合、人框、球與球棒。M04 依序為骨幹、SS2D、Transformer、讀出。數字代表各區權重位元。容量以實際 QMS 檔案計，1 MB 為 100 萬 bytes。"
    )
    p.heading("與原版的配對差值")
    p.plot(
        "95% 區間",
        [(v[0], v[2], v[3], v[4]) for v in t["代表配置"][2:6]],
        [-1, -0.75, -0.5, -0.25, 0, 0.25],
    )
    p.note(
        "固定模型並按影像配對重抽 1,000 次。區間含 0 表示差異尚不明確，無法據此宣稱等效。"
    )
    p.heading("如何讀分數")
    p.text(
        "YOLO 每張圖先找人，再由 M04 逐人估姿。人框門檻 0.25，批次為 1，使用 Joint4 和 E-1 direct。漏檢和框的位置都會影響 Pose AP。舊版固定外部框的 71.927 AP 另列於歷史資料。"
    )
    p.note(
        f"第一批消融完成 43／43。第二批完成 {completed}／42，含沿用工作。三種子實驗已有 {done}／15 組串接分數。"
    )
    yield p

    p = Page(
        "YOLO 的融合區適合哪種 4 位元方法？",
        "只替換 S16 的特徵融合區　／　固定 M04 為 6、4、6、7 位元",
    )
    p.heading("T4 的串接姿態最高，L4 的球偵測最高")
    p.table(
        "方法|人框 AP|球 AP|球棒 AP|MLB 球 F1|Pose AP|姿態 F1|總 MB",
        [13, 12, 12, 12, 15, 12, 12, 12],
        [r[:-1] for r in t["YOLO"]],
        emphasis="T4",
    )
    p.note(
        "人框和姿態在 COCO 評分。球與球棒 AP 使用 BBAT 驗證集 683 張，MLB 球 F1 使用測試集 408 張。"
    )
    p.text(
        "相對直接等距量化 W4，T4 提高 2.779 Pose AP。相對特徵加權 F4，T4 多用 0.359 MB，提升 0.350 AP，探索性 95% 區間為 [+0.124, +0.787]。"
    )
    p.text(
        "T4 用局部與全圖統計校正，L4 只用全圖統計。兩者 Pose AP 差 +0.037，95% 區間為 [−0.261, +0.268]。球棒以 H4 最高，MLB 球 F1 以 N4 最高，應依任務選擇。"
    )
    p.heading("實際影片的 294 幀")
    vid = data["video"]
    ref = vid["original_moving"]
    shots = [
        [
            "原版",
            vid["models"]["balanced"]["agreement"]["persons"]["reference"],
            None,
            None,
            str(ref["hits"]) + "/33",
            str(ref["top1"]) + "/33",
        ]
    ]
    for key, title in [("balanced", "平衡版"), ("compact", "精簡版")]:
        d = vid["models"][key]
        shots.append(
            [
                title,
                d["agreement"]["persons"]["predicted"],
                d["difference"]["persons"]["median"],
                d["difference"]["bats"]["median"],
                str(d["moving"]["hits"]) + "/33",
                str(d["moving"]["top1"]) + "/33",
            ]
        )
    p.table(
        "版本|人次|手腕差 px|棒端差 px|找到球|最高分選對",
        [17, 14, 17, 17, 16, 19],
        shots,
    )
    p.text(
        "平衡版的手腕與球棒端點更接近原版。差距是原圖像素的中位數，配對門檻為 IoU 0.5。移動球僅目視核對第 97 到 129 幀。只有一段影片，這項結果限於檢查輸出穩定性。"
    )
    yield p

    p = Page(
        "MambaPose 的精度損失出在哪裡？",
        "固定精簡版 YOLO 的 10,750 個人框　／　M04 前三區用相同方法，讀出維持 W8",
    )
    p.heading("F4 的 Pose AP 最高，T4 的姿態 F1 最高")
    p.table(
        "方法|Pose AP|姿態 F1|手腕 PCK|總 MB|選格異 %|中位 px|P90 px",
        [13, 12, 12, 14, 12, 13, 12, 12],
        [r[:-1] for r in t["MambaPose"]],
        emphasis="F4",
    )
    p.note(
        "以 W8 為對照，列出選格不同的比例與座標差。單位為 192 × 256 裁切上的像素。P90 為第 90 百分位。"
    )
    p.text(
        "T4 相較 F4 的 Pose AP 差為 −0.013，95% 區間為 [−0.129, +0.303]。兩者大小幾乎一樣。B4 採學習尺度加跨組修正，再省 0.251 MB，Pose AP 較 T4 低 0.051。"
    )
    p.text(
        "若只改 SS2D，其餘兩區保留 T4，採時間特性校正 M4 後的 AP 差為 −0.004，95% 區間 [−0.247, +0.090]。換成 SD4 則下降 1.099 AP，應保留 SS2D 的精度。"
    )
    p.heading("如何理解這些方法")
    p.text(
        "W4 將權重映射到等距格點。LSQ4 固定權重，按輸入特徵能量加權，擬合尺度 24 步。這裡只能評估本地尺度擬合的效果，尚未比較完整的 LSQ 聯合訓練。SD4 用零和正負二次冪，LSSD4 再學習分組尺度。"
    )
    p.text(
        "F4 依輸入特徵加權擬合。J4 和 H4 使用等距碼值，N4 和 T4 依分布選取不等距碼值。H4 和 T4 另以輸入特徵的相關性修正不同組之間的誤差。下一頁單獨比較這兩個設計。"
    )
    p.heading("推論的整數範圍")
    p.text(
        "兩個模型的自訂 GPU 核心檢查均未發現浮點指令。矩陣輸入以分組 INT8 為主，敏感狀態、部分輸出及查表用 INT16，累加與定點運算可用 INT32 或 INT64。離線訓練、座標映射和評分可使用浮點。"
    )
    p.note(
        "混合查表壓縮維持保留。容量數字只反映兩份模型檔案，不代表執行速度或顯存占用。"
    )
    yield p

    p = Page(
        "哪一項量化設計有數據支持？",
        "每次只改一個模型　／　同一批影像配對重抽 10,000 次　／　單位為 Pose AP 差",
    )
    p.heading("4 位元的兩項主要效果仍有不確定性")
    effects = [
        (r[0] + "　" + r[1].replace("主效應", ""), r[2], r[5], r[6])
        for r in t["配對差異"]
        if r[5] is not None
    ]
    p.plot("98.75% 區間", effects, [-0.2, 0, 0.2, 0.4, 0.6])
    p.text(
        "每個模型比較兩項設計。固定另一項設計後分別計算效果，再取平均。四項經多重比較校正的區間均包含 0，現有資料無法確定哪個機制單獨帶來穩定增益。"
    )
    p.text(
        "追加比較完整組合 T4 和 J4，YOLO 的 AP 差為 +0.276，95% 區間 [−0.082, +0.598]。M04 的 AP 差為 +0.396，區間 [+0.085, +0.641]。這項探索同時改變兩個因素。"
    )
    p.heading("3 位元的向量訓練增益在兩種 YOLO 上都能觀察到")
    p.table(
        "M04 前三區|YOLO|訓練前 AP|訓練後 AP|AP 差|95% 區間",
        [17, 13, 15, 15, 12, 28],
        [[*v[:4], f"{v[4]:+.3f}", ci(*v[5:7])] for v in t["QAT 轉移"]],
    )
    p.text(
        "只訓練權重分組倍率，讓低位元模型更接近 W8 的輸出向量。3 位元在兩種 YOLO 上都提升約 1 AP。平衡版與精簡版的增益差為 −0.122，95% 區間 [−0.327, +0.275]。"
    )
    p.text(
        "4 位元約提升 0.1 AP，兩個區間都涵蓋 0。兩組訓練分別由 T3／M3／T3 與 T4／M4／F4 起步，Transformer 的方法也不同，無法單獨歸因於位元數。"
    )
    p.heading("論文可以支持的結論")
    p.text(
        "目前較有力的結果是同一個低位元姿態模型經倍率訓練後，換用兩種偵測器都能改善精度。這組比較只用一個訓練種子。區間呈現影像變異，跨種子的結果另列。"
    )
    p.note(
        "AP 差由完整精度相減後取三位小數。COCO val2017 已用於前期選型，推廣至新資料仍須獨立驗證。"
    )
    yield p

    p = Page(
        "3 位元模型該先改善選格，還是座標？",
        "以 W8 的輸出分別替換格子或座標　／　保留低位元信心和同一批偵測人框",
    )
    p.heading("向量訓練後，替換回歸座標仍能多挽回 0.799 AP")
    p.text(
        "模型先替每個關節選出一格，再預測該格內的座標。只換選格時，採用 W8 選出的格子，座標仍由低位元模型給出。只換回歸時，沿用低位元選格，改讀 W8 在同一格預測的座標。"
    )
    p.table(
        "資料|3 位元模型|原本 AP|只換選格|只換回歸|都換|回歸減選格",
        [12, 20, 13, 13, 13, 12, 17],
        t["選格診斷"],
    )
    p.note(
        "開發及確認集使用標註框，COCO 使用精簡版 YOLO。以上組合需要兩個模型的中間結果，僅用於診斷。"
    )
    p.heading("同一批 COCO 影像上，回歸帶來的改善較大")
    comparisons = [
        (v[0] + "　" + v[1].replace("只換回歸 − 只換選格", "回歸減選格"), *v[2:5])
        for v in t["配對差異"]
        if v[0] in ("訓練前", "向量訓練後") and v[1] not in ("都換", "交互作用")
    ]
    p.plot("95% 區間", comparisons, [0, 0.5, 1, 1.5, 2, 2.5])
    p.text(
        "在向量訓練後，只替換回歸座標提升 1.227 AP，只替換選格提升 0.428 AP。兩者都換提升 1.493 AP。因為選格會影響讀取的座標，兩項效果無法直接相加。"
    )
    p.heading("下一步優先檢查同一格內的座標精度")
    p.text(
        "建議另外固定選格與信心，比較直接約束同格座標、只約束格子分數差，以及兩者同時使用。這能檢查回歸監督能否追回精度。目前交叉實驗無法將損失歸因到 SS2D 或 Transformer。"
    )
    p.note(
        "探索性診斷使用 1,000 次配對重抽。回歸減選格直接在每次重抽內相減，保留兩個分數間的相關性。"
    )
    yield p

    p = Page(
        "用座標距離加權，能改善正式串接嗎？",
        f"5 種方法 × 3 個訓練種子　／　15 組訓練與確認均完成　／　{done} 組已取得串接分數",
    )
    p.heading("標註框上的平均表現接近，仍需檢查穩定性")
    p.text(
        "固定 3／3／3／8 位元。每個種子用相同的 2,048 份裁切與 8 輪預算，只調整前三區 53 個矩陣的倍率。依同一個向量目標選輪。12 次新訓練，另沿用 3 組已訓練模型。"
    )
    p.table(
        "方法|開發 AP|確認 AP|串接 AP|已評種子",
        [22, 22, 22, 22, 12],
        [
            [
                v[0],
                *[
                    f"{v[i]:.3f} ± {v[i + 1]:.3f}" if v[i] is not None else "—"
                    for i in (1, 3, 5)
                ],
                str(v[7]) + "/3",
            ]
            for v in t["三種子平均"]
        ],
        emphasis="回歸座標距離",
    )
    p.note(
        "平均值 ± 三個種子的樣本標準差。開發集有 1,461 個標註框，確認集有 1,654 個。串接平均需同方法三個種子完成。"
    )
    p.text(
        "格心距離依兩個候選格中心的距離加權。新方法改用 W8 在這兩格預測的座標距離，調整候選格分數的訓練權重。兩者都保留向量損失。錯位對照將權重沿關節移動一位。"
    )
    p.text(
        "確認集上，新方法比格心距離平均高 0.022 AP。三個種子各差 +0.055、+0.129、−0.117。開發集平均則低 0.244 AP，尚未看到一致優勢。"
    )
    p.heading("完整串接的判定")
    if data["final"]:
        p.table(
            "對照|1221|1222|1223|平均差|種子 SD|98.75% 區間",
            [16, 10, 10, 10, 12, 12, 30],
            [[v[0], *v[1:6], ci(*v[6:])] for v in t["新方法對照"]],
        )
        p.text(
            "回歸座標距離相對向量與格心距離的校正區間下限均大於 0，符合另做 4 位元驗證的條件。"
            if data["final"]["advance"]
            else "回歸座標距離未同時通過向量與格心距離兩項比較的門檻，保留 3 位元結果，暫不擴到 4 位元。"
        )
    else:
        p.table(
            "訓練方式|種子 1221|種子 1222|種子 1223",
            [31, 23, 23, 23],
            [
                [
                    a,
                    *[
                        next(r[8] for r in t["三種子訓練"] if r[0] == s and r[1] == a)
                        for s in SEEDS
                    ],
                ]
                for a in ARMS.values()
            ],
        )
        p.text(
            "尚未取得完整的跨種子統計。只有當新方法相對向量、格心距離的兩個校正區間下限都高於 0，才建議繼續驗證 4 位元。未完成的成績以破折號標示。"
        )
    p.note(
        "同種子內用新方法減去對照，再取平均。預設按影像配對重抽 10,000 次，四項比較各列 98.75% 區間。個別分數、訓練曲線與模型設定見 results.xlsx。"
    )
    yield p


def publish():
    import subprocess
    from zipfile import ZIP_DEFLATED, ZipFile

    data = build()
    completed = data["completed"]
    count = data["total"]
    check(count == 53 + completed, "combined runs")
    check(
        read(HERE / "sources.json")["base"]["commit"].startswith("6080a77"), "revision"
    )
    check(abs(data["runs"]["reference"]["AP"] - 70.941) < 0.0005, "AP")
    with TemporaryDirectory(dir=OUTPUT) as temp:
        dest = Path(temp)
        caption = f"{data['stamp']} 台北時間。COCO val2017 5,000 張。{count} 組整數串接，另列原版。三種子正式評分 {completed}／15。容量與雙 W8 的 31.138 MB 比較。"
        export(
            dest / "results.xlsx",
            data,
            data["tables"],
            picks=PICKS,
            intro=data["intro"],
            caption=caption,
        )
        tab = data["tables"]["完整串接"]
        write_csv(dest / "systems.csv", tab["headers"], tab["rows"])
        md = [
            "# 第 06 組整數量化結果",
            caption,
            "[PDF](summary.pdf) · [Excel](results.xlsx) · [完整串接 CSV](systems.csv) · [佇列進度](../sites/STATUS.md) · [逐組分數](../sites/RESULTS.md)",
            "評分採 system 版本 6080a77。資料表的破折號表示缺少對應成績或不適用。",
        ]
        files = []
        for i, page in enumerate(pages(data), 1):
            files.append(dest / f"page-{i}.pdf")
            md.append(page.finish(files[-1], i, data["stamp"]))
        md.extend(
            [
                "## 實驗與重建資料",
                "[前兩輪資料與部署記錄](../../overview/REPORT.md) · [消融結果](../ablation/RESULTS.md) · [三種子設定](../sites/plan.json) · [追加比較](paired.json) · [選格與回歸設計](../../../../docs/sites06.md)",
                "封裝曾因未傳入 DISABLE_PTXAS_OPT=1 而中止，修正後沿用原訓練輸出，12 組皆通過驗證。[首輪紀錄](../sites/first-attempt/STATUS.md) · [工作紀錄](../sites/worker.log)",
                "在 quantize 根目錄執行 `python3 -B -m final06.results_summary` 可由已驗證的檔案重建總表，無須啟動 GPU。追加比較可用 `../mambapose/.venv/bin/python -B -m final06.results_paired` 重新計算。",
            ]
        )
        save_text(dest / "REPORT.md", "\n\n".join(md) + "\n")
        subprocess.run(["pdfunite", *files, dest / "summary.pdf"], check=True)
        bundle = ["results.xlsx", "systems.csv", "summary.pdf", "REPORT.md"]
        with ZipFile(dest / "results.zip", "w", compression=ZIP_DEFLATED) as z:
            for name in bundle:
                z.write(dest / name, name)
            z.write(OUTPUT / "paired.json", "paired.json")
        for name in [*bundle, "results.zip"]:
            os.replace(dest / name, OUTPUT / name)
    print(data["stamp"], count, "integer runs,", completed, "/ 15", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--follow",
        action="store_true",
        help="Refresh whenever the current site queue advances, then exit.",
    )
    args = p.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "mpl"))
    previous = None
    while True:
        status = read(SITE / "queue.json")
        signature = status["started"], status["counts"], status["running"]
        if signature != previous:
            publish()
            previous = signature
        if not args.follow or not status["running"]:
            return
        try:
            os.kill(status["pid"], 0)
        except ProcessLookupError:
            raise SystemExit("GPU worker stopped before finishing its queue")
        time.sleep(60)


if __name__ == "__main__":
    main()
