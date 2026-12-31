"""Reader-facing CSV tables. Preserve full precision in the downloadable measures."""

import csv
from io import StringIO

from .catalog import (
    FOLDER,
    LABELS,
    MODE,
    PREVIOUS,
    ROUTE,
    ZONE,
    C,
    Y,
    condition,
    config,
    displayed,
    label,
)
from .design import Z

DETAIL = {
    "budget": "容量與任務損失折衷，相對全 W8",
    "budget_compact": "容量候選相對新 6/4/6/6",
    **{k: v + "逐區變更" for k, v in ROUTE.items()},
    **{"all_t_" + k: v + "換成同位元全 T" for k, v in ROUTE.items()},
    **{"anchor_" + k: v + "與先前基準" for k, v in ROUTE.items()},
    "uniform_free": "同位元全等距",
    "insert_t": "將入選方法換成同位元 T",
    "replace_t": "將 T 換成同位元第二名",
    "ternary": "只換成本區入選三元法",
    "quad_minus_ternary": "四階減入選三元",
    "input_ternary": "只換成 Aware",
    "ternary_feedback": "三元加入跨組補償",
    "table_feedback": "四階加入跨組補償",
    "feedback_alphabet": "補償後四階減三元",
    "group_alphabet": "補償前四階減三元",
    "activation_routes": "跨層 A8",
    "activation_full": "中間特徵 A8",
    "activation_signs": "中間特徵 A8 加雙符號",
    "activation_sign_effect": "雙符號減一般 A8",
}


def csv_bytes(items):
    items = list(items)
    output = StringIO(newline="")
    writer = csv.DictWriter(output, list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return output.getvalue().encode("utf-8-sig")


def views(row):
    return {
        name + " " + title: row[k][code]
        for k, name in (("dev", "原圖"), ("mirror", "翻轉"))
        for code, title in LABELS.items()
    }


def descriptor(tag, r):
    return PREVIOUS[tag] if tag in PREVIOUS else config(r["key"])


def candidates(d):
    for step in d["steps"]:
        for r in step["rows"]:
            weight = d["regions"][step["zone"]]["methods"][r["method"]]
            yield {
                "路線": ROUTE[step["track"]],
                "步驟": step["stage"],
                "調整區": ZONE[step["stage"] - 1],
                "起點": config(step["start"]),
                "方法": label(r["method"]),
                "權重位元": r["bits"],
                "此區名次": r["rank"] or "維持 W8",
                "同位元名次": r["within"] or "",
                "入選": "是" if r["rank"] == 1 else "否",
                "實測完整配置": config(r["key"]),
                "綜合損失": r["score"],
                "原圖損失": r["dev_loss"],
                "翻轉損失": r["mirror_loss"],
                "單一人類別整數檔 B": r["raw"],
                "部署權重 B": r["bytes"],
                "區內逐層相對平方誤差中位數 %": weight["error"],
                "全圖加權相對誤差中位數 %": weight["global_error"],
                "物件加權相對誤差中位數 %": weight["roi_error"],
                "量化後零值比例 %": weight["zero"],
                "新增全零輸出通道數": weight["erased"],
                **views(r),
            }


def choices(d):
    for s in d["steps"]:
        control, lead, second = s["rows"][:3]
        role = next(
            c
            for c in d["comparisons"]
            if c["kind"] == s["track"] and c["region"] == s["stage"]
        )
        r = d["results"][role["tag"]]
        yield {
            "路線": ROUTE[s["track"]],
            "步驟": s["stage"],
            "調整區": ZONE[s["stage"] - 1],
            "起點": config(s["start"]),
            "候選數": len(s["rows"]) - 1,
            "入選": label(lead["method"]),
            "入選後": config(s["winner"]),
            "入選損失": lead["score"],
            "維持本區 W8 損失": control["score"],
            "第二名": label(second["method"]),
            "第二名損失": second["score"],
            "本步減少 B": control["bytes"] - lead["bytes"],
            "部署權重 B": lead["bytes"],
            "正式人框 AP": r["person_AP"],
            "串接 Pose AP": r["pose_AP"],
            "比上一步 Pose AP 變化": role["delta"],
            "正式球 AP": r["ball_AP"],
            "正式球棒 AP": r["bat_AP"],
            "正式 MLB 球 F1": r["mlb_F1"],
        }


def ternary(d):
    for r in d["matched"]:
        formal = next(
            (
                v
                for k, v in d["results"].items()
                if v["key"] == r["key"] and v["mode"] == "original"
            ),
            None,
        )
        yield {
            "條件": "逐區原起點" if r["context"] == "step" else "最終配置換一區",
            "區域": ZONE[r["stage"] - 1],
            "原配置": config(r["start"]),
            "方法": label(r["method"]),
            "實測配置": config(r["key"]),
            "位元": 2,
            "可用數值": 3 if r["method"] in ("aware", "trif") else 4,
            "跨組補償": "有" if r["method"] in ("trif", "t2") else "無",
            "損失": r["score"],
            "單一人類別整數檔 B": r["raw"],
            "部署權重 B": r["bytes"],
            "同一配置正式 Pose AP": formal["pose_AP"] if formal else "",
            **{
                f"同一配置正式{v}": formal[k] if formal else ""
                for k, v in LABELS.items()
            },
            **views(r),
        }


def weights(d):
    for zone, area in zip(Z, ZONE, strict=True):
        g = d["regions"][zone]
        for m, v in g["methods"].items():
            yield {
                "區域": area,
                "矩陣數": g["layers"],
                "保留權重數": g["n"],
                "原非零輸出通道數": g["active"],
                "方法": label(m),
                "權重位元": d["legend"][m][1],
                "原各層最大 1% 的平方和占比 %": g["top"],
                "量化後零值 %": v["zero"],
                "量化後正值 %": v["positive"],
                "非零轉全零輸出通道": v["erased"],
                "各層相對平方誤差中位數 %": v["error"],
                "全圖輸入能量加權誤差中位數 %": v["global_error"],
                "物件附近輸入能量加權誤差中位數 %": v["roi_error"],
            }


def storage(d):
    for r in d["history"]:
        nodes = r["nodes"]
        out = {
            "配置": config(r["key"]),
            "儲存方式": MODE[r["mode"]],
            "測量形狀": "1 × 3 × 384 × 672",
        }
        for source in (nodes, nodes[-3:]):
            title = "七處合計" if len(source) == 7 else "三層金字塔"
            out.update(
                {
                    title + name + " B": sum(n[k] for n in source)
                    for k, name in (
                        ("wide", "原 INT32"),
                        ("codes", "INT8 碼"),
                        ("scales", "INT16 尺度"),
                    )
                }
            )
        yield {**out, **views(r)}


def sensitivity(d):
    for block in d["subset"]:
        for r in block["rows"]:
            yield {
                "路線": ROUTE[block["track"]],
                "區域": ZONE[block["stage"] - 1],
                "範圍": "前兩名" if block["kind"] == "top" else "4 bit 前兩名與 T4",
                "方法": label(r["method"]),
                "配置": config(r["key"]),
                "原始損失": r["original"],
                "去重後損失": r["score"],
                "原第一名": label(block["original"]),
                "去重後入圍者第一名": label(block["subset"]),
            }


def formal(d):
    for tag, r in d["results"].items():
        screen = next((x for x in d["operating"]["rows"] if x["tag"] == tag), None)
        roles = [c for c in d["comparisons"] if c["tag"] == tag]
        desc = PREVIOUS.get(tag) or DETAIL[roles[0]["kind"]]
        pos = roles[0]["region"] if roles else 0
        yield {
            "紀錄": tag,
            "目的": desc,
            "調整區": ZONE[pos - 1] if pos else "",
            "YOLO": descriptor(tag, r),
            "特徵儲存": MODE[r["mode"]],
            "人框數": r["boxes"],
            "人框 AP": r["person_AP"],
            "串接 Pose AP": r["pose_AP"],
            "Pose F1": r["pose_F1"],
            "Pose 計算來源": r["pose_source"] or "無人框",
            "YOLO 部署權重 B": r["bytes"],
            "MambaPose 部署權重 B": d["mamba"],
            "合計 B": r["bytes"] + d["mamba"],
            "相對全 W8 最大退步": screen["peak"] if screen else None,
            "最大退步項目": LABELS[screen["weak"]]
            if screen and screen["peak"]
            else "—",
            "容量與正式成績 Pareto 前緣": ("是" if screen["efficient"] else "否")
            if screen
            else "另測特徵儲存",
            **{v: r[k] for k, v in LABELS.items() if k != "person_AP"},
            **{
                "BBAT 去重 " + v: d["unique"].get(tag, {}).get(k, "")
                for k, v in list(LABELS.items())[:5]
            },
            "YOLO 權重 SHA256": r["qms"],
            "人框 SHA256": r["box_hash"],
        }


def contrasts(d):
    for c in d["comparisons"]:
        a, b = c["tag"], c["reference"]
        u, v = d["results"][a], d["results"][b]
        yield {
            "比較": DETAIL[c["kind"]],
            "區域": ZONE[c["region"] - 1] if c["region"] else "",
            "A 紀錄": a,
            "A 配置": descriptor(a, u),
            "A 特徵": MODE[u["mode"]],
            "B 紀錄": b,
            "B 配置": descriptor(b, v),
            "B 特徵": MODE[v["mode"]],
            "A 減 B 權重 B": c["bytes"],
            "Pose AP 差": c["delta"],
            "95% 下界": c["low"],
            "95% 上界": c["high"],
            "同組比較數": c["n"],
            "同組校正下界": c["adjusted_low"],
            "同組校正上界": c["adjusted_high"],
            **{title + " 差": u[k] - v[k] for k, title in LABELS.items()},
        }


def tradeoffs(d):
    b = d["budget"]
    front = set(b["front"])
    for r in sorted(b["rows"], key=lambda x: x["bytes"]):
        key = r["key"]
        chosen = [p for p in b["offers"] if p["key"] == key]
        a, s = r["inputs"]
        yield {
            "YOLO 配置": config(key),
            "權重位元": "/".join(str(d["legend"][m][1]) for m in key.split("_")),
            "部署權重 B": r["bytes"],
            "兩模型合計 B": r["bytes"] + d["mamba"],
            "比 YOLO W8 少 B": b["w8"] - r["bytes"],
            "八項最大加權退步": r["peak"],
            "退步最多的項目": LABELS[r["weak"]] if r["peak"] else "無",
            "八項綜合損失": r["score"],
            "容量與最大退步 Pareto 前緣": "是" if key in front else "否",
            "人框資料取自": config(a),
            "球類資料取自": config(s),
            "開發分數來源": "整機覆核"
            if chosen
            else "同一配置"
            if a == s
            else "同一前段分支合併",
            "入圍條件": "、".join(map(condition, chosen)),
            "QMS SHA256": r["qms"],
        }


def operating(d):
    for p in d["operating"]["picks"]:
        t = p["tag"]
        r = d["results"].get(t)
        summary = next((a for a in d["operating"]["rows"] if a["tag"] == t), None)
        yield {
            "相對原系統最大 Pose AP 退步": p["pose"],
            "相對全 W8 的每項任務最大退步": p["task"],
            "達標配置數": p["feasible"],
            "最小配置": displayed(d, t) if t else "沒有達標配置",
            "代號": t,
            "YOLO 權重 B": r["bytes"] if t else None,
            "兩模型合計 B": r["bytes"] + d["mamba"] if t else None,
            "Pose AP": r["pose_AP"] if t else None,
            "八項最大退步": summary["peak"] if t else None,
            "退步最多的項目": LABELS[summary["weak"]] if t and summary["peak"] else "—",
            **{title: r[k] if t else None for k, title in LABELS.items()},
        }


def old_training(d):
    for q in d["previous_qat"].values():
        for r in q["rows"]:
            yield {
                "原融合區 QAT": q["title"],
                "種子": r["tag"][-4:],
                "配置代號": r["tag"],
                "YOLO 權重 B": r["bytes"],
                "兩模型合計 B": r["bytes"] + d["mamba"],
                "Pose AP": r["pose_AP"],
                "三次平均 AP": q["pose_AP"],
                "三次樣本標準差": q["sd"],
                "八項最大退步": r["peak"],
                "最大退步項目": LABELS[r["weak"]],
                "符合示例門檻": "是" if r["ok"] else "否",
                **{title: r[k] for k, title in LABELS.items()},
            }


def files(d):
    plans = [
        (Y, "steps", choices),
        (Y, "budget", tradeoffs),
        (C, "operating", operating),
        (C, "prior-qat", old_training),
        (Y, "candidates", candidates),
        (Y, "two-bit", ternary),
        (Y, "weights", weights),
        (Y, "activations", storage),
        (Y, "duplicates", sensitivity),
        (C, "pipeline", formal),
        (C, "comparisons", contrasts),
    ]
    return {
        f"{area}/{FOLDER}/{name}.csv": csv_bytes(func(d)) for area, name, func in plans
    }
