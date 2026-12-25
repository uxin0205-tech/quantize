"""Separate protocols and keep numerical precision for the downloadable tables."""

import csv

from .method_plan import LAB, MFITS, SYSTEM, M, Y
from .overview_data import audit_jobs, ensure, number, records, relative
from .protocol import RUN, read, sha
from .system_catalog import FIELDS, S16_NAMES, history

PICKS = [
    ("最高 AP", "w8-w6467"),
    ("平衡版", "balanced-w6467"),
    ("等權框座標", "yequal-w6467"),
    ("標準精簡版", "compact-w6467"),
    ("19 MB 內最高 AP", "ygate-mvector"),
    ("19 MB 內簡化版", "compact-mvector"),
    ("最小檔案", "yfour-mchoice"),
    ("兩側 W8 對照", "w8-w8"),
]
ZONE = {
    "readout": "輸出頭",
    "backbone": "骨幹",
    "neck": "特徵融合",
    "pose": "球與球棒",
    "detect": "人框",
    "transformer": "Transformer",
    "ss2d": "SS2D",
}
LOCAL = {
    "t6": "原版",
    "azflat": "等權・兩者",
    "azgate": "門檻・兩者",
    "azroll": "錯位・兩者",
    "azequalcls": "等權・分類",
    "azgatecls": "門檻・分類",
    "azrolledcls": "錯位・分類",
    "azequalbox": "等權・框座標",
    "azgatebox": "門檻・框座標",
    "azrolledbox": "錯位・框座標",
}
SEG = [
    "完整串接",
    "固定原框",
    "配對比較",
    "模型索引",
    "球與球棒",
    "逐區比較",
    "人框校準",
    "倍率訓練",
    "訓練曲線",
    "查表儲存",
    "查表敏感度",
    "固定外框",
    "開發初篩",
    "影片偵測",
    "影片關節",
    "關節分數",
    "歷史成績",
    "來源索引",
    "佇列",
    "工作明細",
    "全部配對",
    "交互作用",
]


def table(headers, rows):
    rows = list(rows)
    ensure(
        all(len(r) == len(headers) for r in rows), headers, len(rows[0]) if rows else 0
    )
    return {"headers": headers, "rows": rows}


def use_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = csv.reader(f)
        return table(next(data), [list(map(number, r)) for r in data])


def ledger(data):
    entries = data["runs"]
    headings = [
        "組合 ID",
        "階段",
        "YOLO",
        "S16 位元",
        "MambaPose",
        "M04 位元",
        "Pose AP",
        "差原版",
        "差下限",
        "差上限",
        "F1",
        "QMS MB",
        "省下 %",
        "有效前緣",
        "人框數",
        "NMS 後",
        "AP50",
        "AP75",
        "AP_M",
        "AP_L",
        "AR",
        "AR50",
        "AR75",
        "AR_M",
        "AR_L",
        "TP",
        "FP",
        "FN",
        "P",
        "R",
        "全關節 PCK",
        "手肘 PCK",
        "手腕 PCK",
        "手臂 PCK",
        "S16 bytes",
        "M04 bytes",
        "合計 bytes",
        "S16 配置",
        "M04 配置",
        "分數證據",
    ]

    def record(r):
        y = data["y"].get(
            r["y"], {"label": "固定原版人框" if r["y"] == "reference" else "原版 S16"}
        )
        m = data["m"].get(r["m"], {"label": "原版 M04"})
        return [
            r["id"],
            r["group"],
            y["label"],
            y.get("bits"),
            m["label"],
            m.get("bits"),
            r["AP"],
            r["dAP"],
            r["lo"],
            r["hi"],
            r["F1"],
            r["bytes"] / 1e6 if r["bytes"] else None,
            r.get("saving"),
            "是" if r.get("front") else "",
            *[
                r[k]
                for k in (
                    "boxes",
                    "after_nms",
                    "AP50",
                    "AP75",
                    "AP_M",
                    "AP_L",
                    "AR",
                    "AR50",
                    "AR75",
                    "AR_M",
                    "AR_L",
                    "TP",
                    "FP",
                    "FN",
                    "P",
                    "R",
                    "all",
                    "elbows",
                    "wrists",
                    "arms",
                )
            ],
            y.get("bytes"),
            m.get("bytes"),
            r["bytes"],
            y.get("key"),
            m.get("key"),
            r["proof"],
        ]

    ordered = sorted(entries.values(), key=lambda x: -x["AP"])
    t = {}
    t["完整串接"] = table(
        headings,
        [record(entries["reference"]), *[record(r) for r in ordered if r["bytes"]]],
    )
    t["固定原框"] = table(
        headings, [record(r) for r in ordered if r["group"] == "固定原框"]
    )
    t["模型索引"] = table(
        [
            "模型",
            "ID",
            "說明",
            "分區位元",
            "實際權重配置",
            "QMS bytes",
            "檔案位置",
            "QMS SHA256",
            "套件 SHA256",
        ],
        (
            [
                r[k]
                for k in (
                    "tag",
                    "id",
                    "label",
                    "bits",
                    "key",
                    "bytes",
                    "path",
                    "hash",
                    "manifest",
                )
            ]
            for m in ("y", "m")
            for r in data[m].values()
        ),
    )
    for key, d in [("配對比較", "pairs"), ("全部配對", "all_pairs")]:
        t[key] = table(
            [
                "前者",
                "後者",
                "AP 差",
                "95% 下限",
                "95% 上限",
                "F1 差",
                "F1 下限",
                "F1 上限",
                "AP 區間含 0",
            ],
            (
                [
                    *name.split(" / "),
                    r["AP"]["delta"],
                    *r["AP"]["CI95"],
                    r["F1"]["delta"],
                    *r["F1"]["CI95"],
                    "是" if r["AP"]["CI95"][0] <= 0 <= r["AP"]["CI95"][1] else "否",
                ]
                for name, r in data[d].items()
            ),
        )
    t["交互作用"] = table(
        ["效應", "AP 差", "95% 下限", "95% 上限", "F1 差", "F1 下限", "F1 上限"],
        (
            [k, r["AP"]["delta"], *r["AP"]["CI95"], r["F1"]["delta"], *r["F1"]["CI95"]]
            for k, r in data["interaction"].items()
        ),
    )
    t["關節分數"] = table(
        ["組合 ID", "關節", "標註", "匹配", "命中", "PCK 全部", "PCK 已匹配"],
        data["joints"],
    )
    return t


def yolo(data, t):
    maps = read(RUN / "s16/reduction.json")["models"]
    old = read(RUN / "s16/formal.json")["rows"]
    all_rows = {name: old[v["key"]] for name, v in maps.items() if v["key"] in old}
    new = read(Y / "bbat.json")
    ensure(new["compact"] == all_rows["compact"], "Detector overlap")
    rows = []
    for name, v in {**all_rows, **new}.items():
        if name in maps:
            proof = maps[name]
            label = S16_NAMES[name]
        else:
            proof = read(LAB / "models" / name / "model.json")["reduction"]
            label = data["y"][name]["label"]
        b = v["bbat"]
        m = v["mlb"]["ball"]
        ensure(
            b["images"] == 683
            and m["images"] == 408
            and v["single_class_sha256"] == proof["sha256"],
            name,
        )
        rows.append(
            [
                name,
                label,
                v["key"],
                100 * b["ball_ap"]["AP50_95"],
                100 * b["bat_ap"]["AP50_95"],
                100 * m["f1"],
                m["tp"],
                m["false_positive"],
                m["miss"],
                100 * b["ball"]["f1"],
                100 * b["bat"]["f1"],
                proof["model_bytes"],
            ]
        )
    t["球與球棒"] = table(
        [
            "S16 ID",
            "說明",
            "權重配置",
            "球 AP",
            "球棒 AP",
            "MLB 球 F1",
            "MLB TP",
            "MLB FP",
            "MLB FN",
            "球 F1",
            "球棒 F1",
            "未壓縮整數 bytes",
        ],
        rows,
    )
    loc = read(Y / "local.json")
    t["人框校準"] = table(
        ["範圍", "配置", "原圖人框 AP", "翻轉人框 AP", "較低值"],
        (
            [LOCAL[k.split("_")[2]], k, *loc["AP"][k], min(loc["AP"][k])]
            for k in loc["order"]
        ),
    )


def experiments(t):
    t["逐區比較"] = use_csv(LAB / "development.csv")
    ensure(len(t["逐區比較"]["rows"]) == 43, "region rows")
    t["固定外框"] = use_csv(RUN / "AP.csv")
    t["影片偵測"] = use_csv(SYSTEM / "video.csv")
    v = read(RUN / "m04/study/video.json")
    pipe = read(RUN / "pipeline.json")
    ensure(sha(RUN / "video_06.json") == pipe["file"], "Video result")
    t["影片關節"] = table(
        ["人框來源", "M04", "幀數", "人次", "比較關節數", "中位數 px", "P90 px"],
        [
            [
                "原版固定人框",
                k,
                v["frames"],
                v["people"],
                r["joints"],
                r["median_px"],
                r["p90_px"],
            ]
            for k, r in v["profiles"].items()
        ]
        + [
            [
                pipe["s16"],
                pipe["m04"],
                pipe["frames"],
                pipe["persons"],
                pipe["matched_joints"],
                pipe["median_px"],
                pipe["p90_px"],
            ]
        ],
    )
    pre = read(RUN / "m04/screen.json")
    neck = read(RUN / "s16/screen.json")
    screens = [
        ["YOLO", "特徵融合", 4, i + 1, k, "綜合損失 ↓", neck["loss"][k]]
        for i, k in enumerate(neck["order"])
    ]
    for bits, zones in pre["rankings"].items():
        for zone, methods in zones.items():
            screens.extend(
                [
                    [
                        "MambaPose",
                        ZONE[zone],
                        int(bits),
                        i + 1,
                        r["name"],
                        "開發 AP ↑",
                        r["dev_AP"],
                    ]
                    for i, r in enumerate(methods)
                ]
            )
    t["開發初篩"] = table(
        ["模型", "分區", "位元", "排序", "方法或配置", "依據", "數值"], screens
    )
    stages, jobs = audit_jobs()
    t["佇列"] = table(
        ["名稱", "工作數", "完成", "沿用", "開始", "結束", "記錄"], stages
    )
    t["工作明細"] = table(
        ["來源", "工作", "環境", "狀態", "開始", "結束", "命令", "輸出"], jobs
    )


def qat(data, t):
    fit = []
    curves = []
    for label, root in (
        ("3/3/3/8", RUN / "m04/study"),
        ("3/3/3/8", RUN / "aligned/layers"),
        ("4/4/4/8", M),
    ):
        if root == M:
            names = {v: k for k, v in MFITS.items()}
        elif root.name == "layers":
            names = {v: "fit-" + v for v in ("backbone", "ss2d", "transformer", "pair")}
        else:
            names = {v: v for v in ("vector", "spatial", "plain", "rolled")}
        for trial, model_id in names.items():
            path = (
                root / ("fit" if root == M else "training") / (trial + ".json")
                if root.name != "layers"
                else root / (trial + ".json")
            )
            doc = read(path)
            key = doc["key"]
            bank = [
                read(root / "bank" / v / "diagnostics.json") for v in key.split("_")[:3]
            ]
            d = bank[0]
            mode = {
                "vector": "向量",
                "spatial": "關節距離加權",
                "rolled": "空間錯位",
                "plain": "位置差距",
                "pair": "骨幹與 SS2D",
                "backbone": "只訓練骨幹",
                "ss2d": "只訓練 SS2D",
                "transformer": "只訓練 Transformer",
            }[trial]
            dev = read(root / "dev" / (key + ".json"))["metrics"]["AP"]
            sys = data["runs"].get("compact-" + model_id)
            ensure(all(x["retained"] == d["retained"] for x in bank), model_id)
            fit.append(
                [
                    model_id,
                    label,
                    mode,
                    dev,
                    sys["AP"] if sys else None,
                    d["retained"],
                    len(d["epochs"]) - 1,
                    d["fit"],
                    d["check"],
                    d["optimizer_steps"],
                    *[q["changed"] for q in bank],
                    sum(q["eligible"] for q in bank),
                    key,
                    relative(path),
                ]
            )
            for r in d["epochs"]:
                curves.append(
                    [
                        model_id,
                        label,
                        r["epoch"],
                        r["objective"],
                        100 * r["switch_fraction"],
                        "是" if r["epoch"] == d["retained"] else "",
                    ]
                )
    t["倍率訓練"] = table(
        [
            "訓練 ID",
            "位元",
            "方法",
            "開發 AP",
            "精簡版 S16 串接 AP",
            "保留輪次",
            "總輪次",
            "更新樣本",
            "檢查樣本",
            "步數",
            "骨幹變更",
            "SS2D 變更",
            "Transformer 變更",
            "可用倍率總數",
            "權重配置",
            "來源",
        ],
        fit,
    )
    t["訓練曲線"] = table(
        ["訓練 ID", "位元", "輪次", "檢查損失", "選格變動 %", "保留"], curves
    )


def tables(t):
    ledger_rows = []
    sensitivity = []
    for model, root in (("YOLO", Y), ("MambaPose", M)):
        d = read(root / "tables.json")
        for key, r in d["tables"].items():
            ledger_rows.append(
                [
                    model,
                    key,
                    len(r["sites"]),
                    r["dtype"],
                    r["min"],
                    r["max"],
                    r["n"],
                    r["bytes"],
                    r["after"],
                    r["bytes"] - r["after"],
                    100 * (1 - r["after"] / r["bytes"]),
                    r.get("block"),
                    " | ".join(r["sites"]),
                ]
            )
        ensure(
            sum(r["bytes"] for r in d["tables"].values()) == d["resident_before"]
            and sum(r["after"] for r in d["tables"].values()) == d["resident_after"],
            model,
        )
        for key, r in d["results"].items():
            sensitivity.append(
                [
                    model,
                    key,
                    len(r["sites"]),
                    *[
                        r["delta"].get(k)
                        for k in ("person_AP", "ball_AP", "bat_AP", "mlb_F1", "AP")
                    ],
                    r["saturations"],
                    " | ".join(r["sites"]),
                ]
            )
    t["查表儲存"] = table(
        [
            "模型",
            "表",
            "位置數",
            "原始型別",
            "最低值",
            "最高值",
            "元素數",
            "原始 bytes",
            "混合 bytes",
            "節省 bytes",
            "節省 %",
            "區塊長度",
            "共用位置",
        ],
        ledger_rows,
    )
    t["查表敏感度"] = table(
        [
            "模型",
            "8 位元測試組",
            "變更位置數",
            "人框 AP 差",
            "球 AP 差",
            "球棒 AP 差",
            "MLB F1 差",
            "姿態開發 AP 差",
            "飽和次數",
            "受測位置",
        ],
        sensitivity,
    )


def archives(t):
    src = records(SYSTEM / "sources.csv")
    paths = []
    for v in src:
        f = (SYSTEM / v["相對路徑"]).resolve()
        with f.open(encoding="utf-8-sig", newline="") as inp:
            rd = csv.reader(inp)
            nc = len(next(rd))
            n = sum(1 for _ in rd)
        ensure(n == int(v["紀錄數"]) and nc == int(v["欄位數"]), f)
        paths.append([f.name, n, nc, relative(f), sha(f)])
    t["來源索引"] = table(["來源表", "紀錄數", "欄位數", "專案路徑", "SHA256"], paths)
    history_rows = []
    for r in history():
        f = (SYSTEM / r[-1]).resolve()
        ensure(f.is_file(), f)
        history_rows.append([*r[:4], *map(number, r[4:-1]), relative(f)])
    t["歷史成績"] = table(FIELDS, history_rows)


def collect(data):
    t = ledger(data)
    yolo(data, t)
    experiments(t)
    qat(data, t)
    tables(t)
    archives(t)
    ensure(set(t) == set(SEG), "unexpected tabs")
    return {k: t[k] for k in SEG}
