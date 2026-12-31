"""Generate the study narrative only from the validated measurements."""

from .catalog import MODE, ROUTE, ZONE, config, finalist, label, t_counts
from .design import TRITS
from .value import discussion


def interval(c):
    return f"{c['delta']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]"


def comparison(d, kind, i=None):
    return next(
        c
        for c in d["comparisons"]
        if c["kind"] == kind and (i is None or i == c["region"])
    )


def row(d, methods):
    return next(
        r
        for r in d["results"].values()
        if r["mode"] == "original" and r["key"] == methods
    )


def proxy_table(d):
    """Compare error proxies within a width at the same frozen prefix."""
    output = []
    for step in d["steps"][:4]:
        measures = d["regions"][step["zone"]]["methods"]
        values = []
        for k in ("error", "global_error", "roi_error"):
            hits = 0
            for bits in range(2, 8):
                group = [r for r in step["rows"] if r["bits"] == bits]
                choice = min(
                    group,
                    key=lambda r: (measures[r["method"]][k], r["raw"], r["method"]),
                )
                hits += choice["score"] == group[0]["score"]
            values.append(hits)
        output.append(values)
    return output


def article(d):
    count = t_counts(d)
    always = sum(r["range"] == [0.0, 1.0] for r in d["bands"])
    never = sum(not r["range"] for r in d["bands"])
    primary = d["steps"][:4]
    proxy = proxy_table(d)
    w7 = next(r for r in primary[0]["rows"] if r["method"] == "w7")
    bw = d["regions"]["backbone"]["methods"]
    res = d["results"]
    winner = res[finalist(d)]
    first = {r["method"]: r for r in primary[0]["rows"]}
    n7, t7 = first["n7"], first["t7"]
    first_effect = comparison(d, "insert_t", 1)
    if primary[0]["winner"] != "n7_w8_w8_w8" or not res[first_effect["tag"]][
        "key"
    ].startswith("t7_"):
        raise ValueError("Revisit the N7 versus T7 worked example")
    ref = res["w8"]
    dual = res["seqas"]
    base_delta = next(c for c in d["comparisons"] if c["name"] == "free_w8")
    saving = 100 * (1 - winner["bytes"] / ref["bytes"])
    full_keys = {r["pose_source"] for r in res.values()} - {None}
    tried = [r for r in res.values() if not r["archived"]]
    used = len(
        {
            r["pose_source"]
            for r in tried
            if r["pose_source"] and r["pose_source"] not in d["previous"]
        }
    )
    positions = [r for r in d["subset"] if r["kind"] == "top"]
    switched = [r for r in positions if r["original"] != r["subset"]]
    stability = []
    for step in primary:
        for n in range(3, 8):
            cases = [r for r in step["rows"] if r["bits"] == n]
            stability.append(
                min(cases, key=lambda r: r["dev_loss"])["method"]
                == min(cases, key=lambda r: r["mirror_loss"])["method"]
            )
    output = []
    add = output.append
    add(f"""# YOLO 四區量化，該怎麼選容量和準確度？

[離線互動比較頁](stepwise.html) · [每一步](data/stepwise/steps.csv) · [全部候選](data/stepwise/candidates.csv) · [完整串接](../03-Combined/data/stepwise/pipeline.csv) · [重現方法](code/07-stepwise/)

**T 在 {count["cells"]} 組同位元比較中，{count["min"]} 組達到最低損失，包含 {count["ties"]} 組並列。** 先逐區比較方法，再把容量加入選型。全文的正式 Pose AP 都已串接固定的 MambaPose 6/4/6/7。

{discussion(d)}

## 1　先看四區怎麼選

從原始 YOLO 校正開始。每一步實際評估所有候選並鎖定入選者，後面只沿用已選好的區域。原研究的組合搜尋另外保留在[先前分析](README.md)。

自由路線逐區選出 **{config(winner["key"])}**，Pose AP 為 **{winner["pose_AP"]:.3f}**，YOLO 權重 {winner["bytes"] / 1e6:.3f} MB，較全 W8 減少 {saving:.2f}%。自由路線用來觀察各區的方法偏好。考慮部署容量時請看前面的取捨分析。

三條路線都從 W8 / W8 / W8 / W8 開始。自由路線每區比較 47 個壓縮候選。另兩條各固定一組位元，專門檢查在相同位元限制下，換方法能改變多少。

![四區逐步入選的方法、容量與串接 AP](figures/stepwise-path.svg)

| 路線 | 骨幹 / 融合區 / 人框頭 / 球類頭 | YOLO MB | 人框 AP | Pose AP | 球 AP | 球棒 AP | MLB 球 F1 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for name, tag in [("對照", "w8")] + [
        (title, finalist(d, t)) for t, title in ROUTE.items()
    ]:
        r = res[tag]
        add(
            f"| {name} | {config(r['key'])} | {r['bytes'] / 1e6:.3f} | {r['person_AP']:.3f} | {r['pose_AP']:.3f} | {r['ball_AP']:.2f} | {r['bat_AP']:.2f} | {r['mlb_F1']:.2f} |"
        )
    add(f"""
全 W8 對照指 YOLO 全 W8，姿態模型同樣使用 W6467。兩者合計 {(ref["bytes"] + d["mamba"]) / 1e6:.3f} MB，自由路線則為 {(winner["bytes"] + d["mamba"]) / 1e6:.3f} MB。原 system 的 **70.941** 是另一個參考點。下文中的同條件比較都固定姿態模型。

### 自由路線每次改了什麼？

| 步驟 | 進入本步時的四區 | 入選方法和損失 | 第二名和損失 | 本區維持 W8 的損失 | 本步節省 MB |
|---|---|---:|---:|---:|---:|""")
    for i, s in enumerate(primary):
        old, a, b = s["rows"][:3]
        add(
            f"| {i + 1}　{ZONE[i]} | {config(s['start'])} | {label(a['method'])}　{a['score']:.4f} | {label(b['method'])}　{b['score']:.4f} | {old['score']:.4f} | {(old['bytes'] - a['bytes']) / 1e6:.3f} |"
        )
    add("""
**排名怎麼算？** 原圖和翻轉圖各自用全 W8 當基準。骨幹與融合區同時影響人框、球與球棒。先算八項指標各自退步幾點，進步算 0 分，再取平均，加上最大退步的 0.35 倍。人框頭只用人框 AP 的有號差值，球類頭只用其餘七項。兩個視角按 65% 與 35% 合計，損失愈低愈好。

W8 是每步的現況對照。這輪要求每區都嘗試壓縮，所以 W8 不參與入選。各步採用的指標集合不同，損失只適合在同一步比較。同分時依裁去其餘 79 類後的原始整數檔大小，再依代號排序。表中的容量則是實際打包並完整讀回後的權重檔，每 MB 為 1,000,000 位元組。

""")
    add(f"""
### 骨幹為什麼選 N7，單看人框又會選誰？

單看人框 AP，T7 在兩個視角都高於 N7。原圖是 {t7["dev"]["person_AP"]:.3f} 對 {n7["dev"]["person_AP"]:.3f}，翻轉圖是 {t7["mirror"]["person_AP"]:.3f} 對 {n7["mirror"]["person_AP"]:.3f}。將兩個視角的人框 AP 按同一組比重合計，T7 在 47 個候選中最高。

加入球類任務後，T7 的原圖球 F1 比 W8 低 {d["baseline"]["dev"]["ball_F1"] - t7["dev"]["ball_F1"]:.3f} 點。N7 在原圖只有球棒 F1 退步 {d["baseline"]["dev"]["bat_F1"] - n7["dev"]["bat_F1"]:.3f} 點。翻轉圖則是 T7 較佳。

| 骨幹 | 原圖損失 × 65% | 翻轉損失 × 35% | 綜合損失 | 整份 YOLO 權重 |
|---|---:|---:|---:|---:|
| N7 | {n7["dev_loss"]:.4f} × 0.65 | {n7["mirror_loss"]:.4f} × 0.35 | {n7["score"]:.4f} | {n7["bytes"]:,} B |
| T7 | {t7["dev_loss"]:.4f} × 0.65 | {t7["mirror_loss"]:.4f} × 0.35 | {t7["score"]:.4f} | {t7["bytes"]:,} B |

選完四區後，固定其他三區，單獨把 N7 換回 T7。此時串接 Pose AP 差為 **{interval(first_effect)}**。這次對照直接回答骨幹選法對姿態的影響。

### 人框頭多一個 bit 值得嗎？

固定 N7 骨幹、N7 融合區及 W8 球類頭，用兩個視角的人框 AP 加權比較。C7 是 60.028，T7 是 59.820，且 C7 的整份部署檔比 T7 少 66,173 B。C6 則有 59.942，比 C7 少 0.086 點，檔案再小 173,094 B。C6 與 C7 都值得留給容量搜尋。以上是開發集人框 AP，下一步才是評估整體姿態。

只用兩個 bit 時也有反例。人框頭的 Aware 三元為 10.486，四階 Quad 為 1.907。這時候三元較好，兩者與原 W8 頭的 59.581 仍有很大差距。

## 2　同樣的位元，方法差在哪裡？

W 把權重放到等距刻度。LSQ 讓步階可以學習。SD4 使用二次冪碼值，LSSD4 再調整步階。這裡以固定模型權重做 24 步尺度擬合，屬於 PTQ 階段的比較。先前的整網 QAT 有另外的紀錄。

G 和 F 保留等距步階，分別用全圖或加重物件附近的輸入統計決定碼值。J 讓尺度和碼值一起調。C 和 H 分別從 G 和 J 加入跨組誤差補償。

N 從各區權重分布學非等距碼表，再依輸入選擇每組碼值和步階。L 和 T 都從 N 起步。L 用全圖統計調整組間誤差，T 讓全圖和物件附近各占一半。要分辨碼表與補償的作用，可以先看同一列的 N、L、T。

![4 bit 等距、二次冪和各區實際用到的非等距碼表](figures/stepwise-codebook.svg)

![各區 3 至 7 bit 的同位元比較及 T 的名次](figures/stepwise-methods.svg)

### 用 4 bit 看同一種方法是否適合所有區域

| 區域 | W4 | LSQ4 | SD4 | LSSD4 | N4 | L4 | T4 | 全部 12 種的第一名 |
|---|---:|---:|---:|---:|---:|---:|---:|---|""")
    for i, s in enumerate(primary):
        rows = {r["method"]: r for r in s["rows"] if r["bits"] == 4}
        add(
            "| "
            + ZONE[i]
            + " | "
            + " | ".join(
                f"{rows[m]['score']:.4f}"
                for m in ("w4", "lsq4", "sd4", "lssd4", "n4", "l4", "t4")
            )
            + " | "
            + label(next(iter(rows)))
            + " |"
        )
    ab = {r["method"]: r for r in primary[0]["rows"]}
    neck = {r["method"]: r for r in primary[1]["rows"]}
    left, right = neck["l4"], neck["t4"]
    point = next(
        b["range"][1] for b in d["bands"] if b["stage"] == 2 and b["bits"] == 4
    )
    add(f"""
表格顯示原圖與翻轉圖合計的損失。單看骨幹原圖，N4、L4、T4 的損失依序是 {ab["n4"]["dev_loss"]:.3f}、{ab["l4"]["dev_loss"]:.3f}、{ab["t4"]["dev_loss"]:.3f}。L4 的人框 AP 為 {ab["l4"]["dev"]["person_AP"]:.2f}，T4 的 MLB 球 F1 為 {ab["t4"]["dev"]["mlb_F1"]:.2f}。看哪個任務會影響判斷。20 組同位元比較裡，原圖和翻轉圖有 {sum(stability)} 組的最低損失方法相同，同分時沿用綜合排名順序。

**骨幹 4 bit 的排名為什麼反轉？** 原圖中 N4 領先 T4 約 {ab["t4"]["dev_loss"] - ab["n4"]["dev_loss"]:.3f} 點損失，但翻轉圖中 T4 領先 N4 約 {ab["n4"]["mirror_loss"] - ab["t4"]["mirror_loss"]:.3f} 點。採用事先固定的 65% 和 35% 時，T4 的損失低於 N4。

![骨幹 N4、L4、T4 隨開發圖比重改變的排名](figures/stepwise-reversal.svg)

**固定 N7 骨幹，改測 4 bit 融合區。** L4 和 T4 共用碼表。L4 依全圖統計做跨組補償，T4 也考慮物件附近。原圖上，L4 的球棒端點命中率比全 W8 低 {d["baseline"]["dev"]["endpoints"] - left["dev"]["endpoints"]:.3f} 點，T4 低 {d["baseline"]["dev"]["endpoints"] - right["dev"]["endpoints"]:.3f} 點。翻轉後，球 AP 分別低 {d["baseline"]["mirror"]["ball_AP"] - left["mirror"]["ball_AP"]:.3f} 和 {d["baseline"]["mirror"]["ball_AP"] - right["mirror"]["ball_AP"]:.3f} 點。兩種視角下受影響最大的指標不同。

L4 的原圖與翻轉損失分別是 {left["dev_loss"]:.3f}、{left["mirror_loss"]:.3f}，T4 則是 {right["dev_loss"]:.3f}、{right["mirror_loss"]:.3f}。原圖占比在 {point:.2%} 以下時，T4 可以達到最低損失。採用 65% 時由 L4 勝出，兩種配置的整份權重只差 {abs(left["bytes"] - right["bytes"])} B。這一區的 4 bit 選擇受任務分數影響，容量差很小。

把原圖權重從 0% 連續調到 100%，逐一解出 T 損失不高於其他候選的範圍。共有 {always} 組在整段範圍都由 T 達到最低損失，{never} 組不論如何改變比重都由其他方法勝出，其餘 {20 - always - never} 組只在部分比重成立。這是固定每一步起點的事後檢查，沒有重新選型。

### 為什麼要按區域看權重？

![四區的分組正規化分布與量化誤差](figures/stepwise-weights.svg)

以同一份融合批次正規化後的權重為基準，逐層重讀整數權重，計算誤差平方和除以原權重平方和。人框頭的權重在零附近高度集中，大權重也占去較多平方和。相同的三元門檻套用到不同區域，會抹去不同數量的輸出通道。

例如 Exact 在骨幹把 {d["regions"]["backbone"]["methods"]["exact"]["erased"]} 個原有非零權重的輸出通道變成全零，Group 則有 {d["regions"]["backbone"]["methods"]["group"]["erased"]} 個。原圖人框 AP 依序為 {ab["exact"]["dev"]["person_AP"]:.2f} 和 {ab["group"]["dev"]["person_AP"]:.2f}。通道有保留數值，仍可能無法維持有效預測。[權重診斷表](data/stepwise/weights.csv) 另列全圖與物件附近的輸入能量加權誤差，僅作診斷。

### 只看權重還原誤差，能選對幾次？

例如骨幹 7 bit，W7 的逐層相對平方誤差中位數最低，只有 {bw["w7"]["error"]:.5f}%，N7 為 {bw["n7"]["error"]:.5f}%。拿回任務上比較，W7 的綜合損失是 {w7["score"]:.4f}，在九個候選中排第 {w7["within"]}，N7 則是 {n7["score"]:.4f}。

下表在每區 2 至 7 bit 各選一次。先依權重誤差挑一個方法，再查它有沒有達到該步同位元最低的任務損失，並列也算。加權誤差只使用校正輸入的個別能量，忽略通道間的相關性。

| 區域 | 權重誤差選中 | 全圖加權選中 | 物件附近加權選中 |
|---|---:|---:|---:|""")
    for name, values in zip(ZONE, proxy, strict=True):
        add("| " + name + " | " + " | ".join(f"{n}/6" for n in values) + " |")
    add(
        "| 合計 | "
        + " | ".join(f"{sum(v)}/24" for v in zip(*proxy, strict=True))
        + " |"
    )
    add("""
這是固定前面入選區域的診斷。檢查權重可以發現全零通道及異常值，判斷任務表現則需要保留人框和球類實測。

## 3　把三元和 T 放在同一個 2 bit 條件下

三元限定權重只能取 **−尺度、0、+尺度**。T 包含資料導向碼表與跨組補償。兩者可以拆開測試。主選型先放入五種三元法，以及一個學四個數值的 Quad 對照。

| 三元法 | 怎麼選尺度或門檻 |""")
    add("|---|---|")
    for m in TRITS:
        add(f"| {label(m)} | {d['legend'][m][3]} |")
    add(
        """
鎖定主選型後，固定同一批輸入統計，把跨組補償分別加到 Aware 和 Quad，得到 **Tri+** 和 **T2**。共比較兩個起點、四區與四種方法。第一個起點重現當時選該區的條件，第二個起點固定最終配置的另外三區。補測結果不回頭改動主選型。

![在最後配置中分別替換一區的 2 bit 正式分數](figures/stepwise-two-bit.svg)

| 只替換一區 | 該區選型時最佳三元法 | 換入後 Pose AP | 比最終配置少 MB | 換入後球 AP | 換入後球棒 AP |
|---|---|---:|---:|---:|---:|"""
    )
    for i, s in enumerate(primary):
        m = next(r["method"] for r in s["rows"] if r["method"] in TRITS)
        r = res[comparison(d, "ternary", i + 1)["tag"]]
        add(
            f"| {ZONE[i]} | {label(m)} | {r['pose_AP']:.3f} | {(winner['bytes'] - r['bytes']) / 1e6:.3f} | {r['ball_AP']:.2f} | {r['bat_AP']:.2f} |"
        )
    add("""
這四次替換的其餘三區完全相同。球類頭即使失去偵測能力，也可能完全不改變人框和串接 Pose AP，這時要看球、球棒、端點與 MLB。三元法與四階法使用相同的 2 bit 欄位，尺度、碼表和壓縮後的位元組數仍會不同。[兩位元對照明細](data/stepwise/two-bit.csv)

### 跨組補償比較適合三元還是四階？

固定最終配置中的另外三區，分別算出加補償前後的變化。三元的變化是 Tri+ 減 Aware，四階的變化是 T2 減 Quad。最後用四階的變化減去三元的變化，得到兩者的交互作用。正值表示補償對四階相對有利，仍需對照四種方法的實際分數。

| 替換區域 | 三元補償的 Pose AP 變化 | 四階補償的 Pose AP 變化 | 兩者之差與校正區間 | 球 AP 交互作用 | 球棒 AP 交互作用 |
|---|---:|---:|---:|---:|---:|""")
    for i, e in enumerate(d["interactions"]):
        a, b, q, t = (res[tag]["pose_AP"] for tag in e["tags"])
        add(
            f"| {ZONE[i]} | {b - a:+.3f} | {t - q:+.3f} | {e['delta']:+.3f} [{e['adjusted_low']:+.3f}, {e['adjusted_high']:+.3f}] | {e['effects']['ball_AP']:+.3f} | {e['effects']['bat_AP']:+.3f} |"
        )
    add("""
這是補充分析，Pose AP 的四區間以同一批配對重抽樣做 Bonferroni 校正。球與球棒只列分數變化。若低位元模型都找不到人框，兩者同為零分，單靠差值無法判斷哪一個方法保留了較多有效特徵。

## 4　固定姿態模型後，哪個差異可以解讀？

![固定 MambaPose 的同圖配對比較](../03-Combined/figures/stepwise-pose.svg)

| 比較 | Pose AP 差與 95% 配對區間 | 同組多重比較校正區間 |
|---|---:|---:|""")
    for c in d["comparisons"]:
        k = c["kind"]
        if k == "anchor_free" and c["reference"] == "w8":
            name = "自由比較減全 W8"
        elif k.startswith("all_t_"):
            name = "同位元全 T 減" + ROUTE[k[6:]]
        elif k in ("replace_t", "insert_t"):
            i = c["region"] - 1
            a, b = (res[c[r]]["key"].split("_")[i] for r in ("tag", "reference"))
            name = f"{ZONE[i]} {label(a)} 減 {label(b)}"
        else:
            continue
        add(
            f"| {name} | {interval(c)} | [{c['adjusted_low']:+.3f}, {c['adjusted_high']:+.3f}] |"
        )
    add(f"""
自由路線相對全 W8 的串接差值為 **{interval(base_delta)}**。差值由未四捨五入的分數計算。若區間跨過 0，這批影像無法明確區分方向。區間很窄也需要看實際差距是否值得增加容量。

COCO val2017 共 5,000 張，單張推論，人物門檻 0.25，固定 Joint4 與相同的 W6467。從同一組影像索引重抽 10,000 次，種子 1213。表中是百分位區間，另用 Bonferroni 對同一組比較調整。不同比較組之間沒有再校正。這些區間只涵蓋驗證影像取樣，不涵蓋重新校正、搜尋和再訓練的不確定性。

本次有 {len(tried)} 個新部署條件，另列 5 個先前基準。人框檔的座標、順序與分數逐位元組相同時才沿用姿態輸出。實際新增 {used} 組姿態評估，連同先前基準共引用 {len(full_keys)} 組姿態輸出。沒有符合門檻的人框時記為零分，不會產生姿態輸入。[全部對照與區間](../03-Combined/data/stepwise/comparisons.csv)

## 5　Activation 到底有幾個 bit？

原始動態 A8 在卷積乘法前，用一組 8 個值共用一個 INT16 尺度，碼值為 INT8。RGB 輸入是 UINT8。跨層特徵仍有 INT32。下表固定開發集容量折衷選出的 **{config(res[d["activation_parent"]]["key"])}**，逐一改變特徵儲存方式。

![三層特徵的實際儲存與姿態 AP](figures/stepwise-activations.svg)

| 特徵格式 | Pose AP | 人框 AP | 球 AP | 球棒 AP | MLB 球 F1 |
|---|---:|---:|---:|---:|---:|""")
    for r in (res[d["activation_parent"]], res["seqar"], res["seqaf"], dual):
        add(
            f"| {MODE[r['mode']]} | {r['pose_AP']:.3f} | {r['person_AP']:.3f} | {r['ball_AP']:.2f} | {r['bat_AP']:.2f} | {r['mlb_F1']:.2f} |"
        )
    add(f"""
跨層 A8 把原本下個卷積要做的編碼移到前面，先保存七處共用特徵。本次核對完整人框和兩套球類輸出，位元組都一致。再把殘差、中間特徵與注意力投影也編成 A8，就會多出取整。

**雙符號方法**利用 Q、K 只需做兩種符號比較的特性。在取整前先保留原值與 Hadamard 轉換後的正負號，每個位置實際以一個 INT8 儲存兩個符號。相對一般中間特徵 A8，Pose AP 差為 {interval(comparison(d, "activation_sign_effect"))}。

計入每八個數共用的尺度後，這些一般特徵平均需要 10 bit／值。三層特徵減少的容量只對應該處緩衝區。卷積輸出暫存、累加、注意力內部運算與座標解碼仍保留較寬整數。這次沒有改動 MambaPose 的 activation 格式，也沒有測量晶片面積、能耗或端到端加速。[特徵儲存明細](data/stepwise/activations.csv)

## 6　可重現範圍和限制

原模型對應 system 的 `6080a77`。每個校正來源各 128 張，種子 1220，使用修正後的物件標註。開發集有 600 筆 BBAT、384 張 COCO train2017、256 張 MLB，水平翻轉只算同一批影像的第二個視角。之後另測 683 筆 BBAT、408 張 MLB 和 COCO val2017。

主選型共 266 個候選位置，另有 12 個 W8 對照位置。相同配置只做一次原圖和一次翻轉測量，合計 {d["primary"]} 個不同配置，另有 {d["extra"]} 個兩位元補測配置。這個流程測的是指定順序下的選擇，無法證明所有區域組合的全域最優解。

九個影像子集交叉比對，未發現解碼後像素相同的影像。BBAT 開發集內有 12 對重複影像，正式集有 13 對，標註檔逐對相同。保留每對第一張後，開發集剩 588 張，正式集剩 670 張。只重排三條路線中與 BBAT 有關的各步前兩名，{len(positions)} 組裡有 {len(switched)} 組交換名次。另列自由路線 4 bit 前兩名與 T4。這是入圍者敏感度檢查。[去重比較表](data/stepwise/duplicates.csv)

[完整可核對資料包](data/stepwise/evidence.zip) · [程式說明](code/07-stepwise/) · [回到整合研究](../03-Combined/)
""")
    return "\n".join(output)
