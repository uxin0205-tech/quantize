"""Explain the cost screen and distinguish prespecified choices from observed tradeoffs."""

from .catalog import LABELS, condition, config, displayed, finalist
from .trade import REFERENCE_LIMIT, SYSTEM_AP


def short(d, tag):
    r = d["results"][tag]
    return f"**{displayed(d, tag)}**，YOLO {r['bytes'] / 1e6:.3f} MB，兩模型 {(r['bytes'] + d['mamba']) / 1e6:.3f} MB，串接 Pose AP **{r['pose_AP']:.3f}**"


def discussion(d):
    result = d["results"]
    b = d["budget"]
    index = {r["key"]: r for r in b["rows"]}
    example = d["operating"]["target"]
    tag = example["tag"]
    chosen = d["activation_parent"]
    a = result[chosen]
    w8 = result["w8"]
    trial = {r["tag"]: r for r in d["operating"]["rows"]}
    cost = trial[chosen]
    eligible = next(c for c in b["offers"] if c["id"] == "risk10")
    intro = (
        f"開發階段先把每項指標的容許退步設為 1 點。在 {eligible['feasible']} 組達標配置中，容量最小的是 "
        + short(d, chosen)
        + "。"
    )
    if not eligible["key"]:
        intro = "開發階段的 1 點條件沒有合格候選，因此使用自由比較的參考權重檢查 activation。"
    lines = ["## 先看容量和準確度怎麼取捨", "", intro, ""]
    note = lines.append
    note(
        f"相對全 W8，這組 YOLO 權重少 {(w8['bytes'] - a['bytes']) / 1e6:.3f} MB，串接 Pose AP 差 {a['pose_AP'] - w8['pose_AP']:+.3f}。正式八項指標最多退步 {cost['peak']:.3f} 點，落在{LABELS[cost['weak']]}。"
    )
    note("""
![部署容量限制、最差指標及正式串接](figures/stepwise-cost.svg)

壓縮預算用實際部署檔的位元組數。固定 MambaPose，先看 YOLO 自己要占多少空間，另列兩個模型的總和。1 MB 等於 1,000,000 B。權重大小不包含特徵暫存或另外存放的查表。下表的限制都在開發資料上設定，正式欄位來自另外的完整評估。

| 開發條件 | 實際配置 | YOLO MB | 開發最大退步 | 正式最大退步 | 正式退步最多項目 | 串接 Pose AP |
|---|---|---:|---:|---:|---|---:|""")
    for p in b["offers"]:
        if not p["key"]:
            note(f"| {condition(p)} | 沒有達標配置 | — | — | — | — | — |")
            continue
        t = b["tags"][p["id"]]
        r = result[t]
        entry = trial[t]
        note(
            f"| {condition(p)} | {config(r['key'])} | {r['bytes'] / 1e6:.3f} | {index[r['key']]['peak']:.3f} | {entry['peak']:.3f} | {LABELS[entry['weak']] if entry['peak'] else '無'} | {r['pose_AP']:.3f} |"
        )
    note("""
每項指標先分別算原圖和翻轉圖相對同視角 W8 的退步，進步記為零。兩者以 65% 與 35% 加權後，再找八項中最大的退步。限制退步時選最小的檔案，限制容量時選最大退步最少的配置。以體積和退步作圖，若有另一組至少一項更好且另一項不差，原配置就不在 Pareto 前緣。
    
### 正式成績換一種需求，推薦會改變嗎？
""")
    if tag:
        note(
            f"示例條件為串接 Pose AP 相對原系統 {SYSTEM_AP:.3f} 最多退 {example['pose']:g} 點，另外八項正式指標各比全 W8 最多退 {example['task']:g} 點。在 {example['feasible']} 個達標的配置中，最小的是 "
            + short(d, tag)
            + "。"
        )
        r = result[tag]
        note(
            f"\n依這個條件，真正限制壓縮的是{LABELS[trial[tag]['weak']]}，相對 W8 退 {trial[tag]['peak']:.3f} 點。若更在意其他任務，可以改看下表和[全部 20 組門檻](../03-Combined/data/stepwise/operating.csv)。"
        )
        note("""
| 相對示例選擇的另一組 | 另一組多占 MB | 另一組 Pose AP 差 | 另一組球 AP 差 | 另一組球棒 AP 差 | 另一組 MLB 球 F1 差 | 每多 1 MB 的 Pose AP 變化 |
|---|---:|---:|---:|---:|---:|---:|""")
        for name, t in (
            ("全 W8", "w8"),
            ("自由比較", finalist(d)),
            ("固定 7/4/7/7", finalist(d, "balanced")),
            ("固定 6/4/6/6", finalist(d, "compact")),
            ("先前 6/4/6/6", "compact"),
        ):
            other = result[t]
            diff = (other["bytes"] - r["bytes"]) / 1e6
            slope = (
                (other["pose_AP"] - r["pose_AP"]) / diff if abs(diff) >= 0.01 else None
            )
            note(
                f"| {name} | {diff:+.3f} | {other['pose_AP'] - r['pose_AP']:+.3f} | {other['ball_AP'] - r['ball_AP']:+.3f} | {other['bat_AP'] - r['bat_AP']:+.3f} | {other['mlb_F1'] - r['mlb_F1']:+.3f} | "
                + (f"{slope:+.3f}" if slope is not None else "—")
                + " |"
            )
        note(
            "\n斜率由兩個實測點相減再除以容量差。容量差小於 0.01 MB 時不列斜率。它描述這兩個配置之間的取捨，無法直接外推到其他模型。"
        )
    else:
        note("本輪沒有同時通過示例門檻的配置。")
    note("""
| Pose AP 最多退 | 八項各退 ≤ 1 點 | 八項各退 ≤ 1.5 點 | 八項各退 ≤ 2 點 | 八項各退 ≤ 3 點 |
|---|---|---|---|---|""")
    for lim in (0.25, 0.5, 0.75, 1.0):
        cells = []
        for p in d["operating"]["picks"]:
            if p["pose"] == lim and p["task"] >= 1:
                t = p["tag"]
                cells.append(
                    f"{displayed(d, t)} · {result[t]['bytes'] / 1e6:.3f}" if t else "無"
                )
        note(f"| {lim:g} 點 | " + " | ".join(cells) + " |")
    note(f"""
每格列出正式評估中達標的最小 YOLO 和 MB 數。比較範圍為本輪有完整驗證的原動態 A8 配置，含五組先前基準。這是用正式成績做的事後部署比較，門檻是研究示例，未拿來改動權重或重選開發候選。表內依點估計篩選，並未證明統計上的非劣性。

### 如果允許再訓練呢？

先前有 15 次融合區 QAT。固定 6/4/6/6，每種方法測三個種子。以下按方法分組，避免只挑三次最高的 AP。通過次數使用相同的 {REFERENCE_LIMIT[0]} 點姿態與 {REFERENCE_LIMIT[1]} 點任務門檻。

| 融合區訓練 | 平均 YOLO MB | Pose AP 平均 ± 樣本標準差 | 平均 MLB 球 F1 | 八項最大退步的平均 | 通過次數 |
|---|---:|---:|---:|---:|---:|""")
    for item in d["previous_qat"].values():
        note(
            f"| {item['title']} | {item['bytes'] / 1e6:.3f} | {item['pose_AP']:.3f} ± {item['sd']:.3f} | {item['average']['mlb_F1']:.3f} | {item['peak']:.3f} | {item['ok']}/3 |"
        )
    note(f"""
[訓練對照明細](../03-Combined/data/stepwise/prior-qat.csv) 另列所有種子。補訓有不同的計算成本，這五組和本輪 PTQ 分開解讀。

### 這批容量候選是怎麼來的？

先完成下節三條逐區路線。以骨幹的 4 至 7 bit 入選方法為起點，各位元另保留一個損失距第一名 0.10 點以內最省的候選。融合區另選 3 至 6 bit 的前兩名、T 和最佳等距碼值家族，連同先前已測的組合，得到 {len(b["trunks"]["rows"])} 種前段。先固定兩頭 W8，按四個退步門檻和兩條固定位元路線保留 {len(b["trunks"]["selected"])} 種前段。

每種前段分別配 {len(b["layout"]["heads"][0])} 個人框頭和 {len(b["layout"]["heads"][1])} 個球類頭，含 W8、三元、四階及 3 至 7 bit 入圍者。同一前段的兩個頭不互相輸入，因此可把一列的人框結果與另一列的球類結果交叉組合。先核對相同分支的實測結果一致，另保留三條原路線的實測終點。

共比較 {len(b["rows"]):,} 個完整權重檔，逐一打包解碼，其中 {len(b["front"])} 組位於容量與最大退步的 Pareto 前緣。{len(set(b["tags"].values()))} 個不同的入圍配置都重新跑過原圖和翻轉圖，確認全部指標和交叉組合相同，再做正式串接。這是有限候選下的比較，沒有窮舉全部四區的排列。[完整容量與分支來源](data/stepwise/budget.csv)
""")
    return "\n".join(lines)
