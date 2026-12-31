"""Decode the method actually stored for every measured development candidate."""

from collections import defaultdict

from final06.protocol import ROOT, read, sha

from .guide import method_label
from .share import SHARE, M, Y, save_table


def pct(v):
    return f"{v:.0%}"


def common(k, bits):
    if k == "w8":
        return "整數基準", "以分組倍率還原 8 位元權重，作為該模型的整數對照。"
    if k in ("exact", "paper", "filter"):
        algorithm = {
            "exact": "整張量搜尋最小重建誤差",
            "paper": "用原始三元法的近似門檻",
            "filter": "分別對各輸出濾波器選門檻",
        }[k]
        return "三元量化", algorithm + "，只保留負值、零、正值。"
    if k.startswith("lsq"):
        return (
            "等距碼與可學步階",
            "凍結原權重，擬合分組步階 24 步，逐組保留誤差較小的整數結果。",
        )
    if k in ("sd4", "lssd4"):
        return (
            "二次冪碼",
            "用零與 ±1、2、4、8、16、32、64 表示格點，兩個代碼指向零。"
            + ("再擬合步階 24 步。" if k == "lssd4" else "使用初始步階。"),
        )
    if k == "w" + str(bits):
        return "等距量化", f"每組選尺度，將權重取整到 {bits} 位元的有號整數格。"
    if k == "c" + str(bits):
        return (
            "組內相關性校正",
            f"由 W{bits} 出發，固定步階，按組內輸入的相關性修正權重碼 16 步。",
        )
    return None


def yolo(k, p):
    if "optimize_table" in p:
        what = "連碼表一起更新" if p["optimize_table"] else "保持原有碼表當對照"
        return (
            "碼表再校正",
            f"從 {method_label(Y, p['parent'])} 出發，做 {p['rounds']} 輪特徵校正，{what}。",
        )
    if "scale" in p:
        data = {
            "mixed": "全圖和物體附近各占一半",
            "global": "只統計全圖",
            "diagonal": "只看各輸入自己的能量",
            "bbat": "只看 BBAT 全圖",
            "balanced": "依訊號強度平衡來源",
        }[p["moments"]]
        grid = {
            "fixed": "等距格，固定步階",
            "joint": "等距格，連分組倍率一起調",
            "table": "按區域學非等距碼表與分組倍率",
        }[p["scale"]]
        return "輸入特徵校正", data + "。" + grid + "。"
    if "full_feedback" in p:
        base = method_label(Y, p["parent"])
        shape = "非等距" if base[0] in "NAE" else "等距"
        where = "全圖和物體附近各半" if p["localized"] else "全圖"
        return (
            "跨組誤差修正",
            f"從 {base} 的{shape}格出發，按{where}的輸入統計，輪流補償其他組的量化誤差。",
        )
    if "residual" in p:
        strength, gate, bias = p["residual"]
        return (
            "教師殘差校正",
            f"以 W8 與學生的輸出差為目標，修正量取 {pct(strength)}。"
            + ("只改偏差。" if bias else "重新調整權重和偏差。")
            + ("只套用檢核資料預測會改善的通道。" if gate else "不篩選通道。"),
        )
    mode = {"focus": "高信心位置", "both": "混合位置", "all": "全部位置"}[p["view"]]
    action = "只調偏差" if p["bias_only"] else "重算權重與偏差"
    if p["cls_only"]:
        action += "，限分類分支"
    return (
        "輸出頭校正",
        f"從 {method_label(Y, p['parent'])} 出發，參考 W8 的{mode}，以 {pct(p['fraction'])} 的修正強度{action}。",
    )


def pose(k, p):
    if "group_cap" in p:
        typ = {
            "c": "組內輸入校正",
            "h": "等距跨組修正",
            "w": "等距取整",
            "t": "非等距跨組修正",
        }[p["method"]]
        return (
            "改變分組",
            f"設定分組上限參數 {p['group_cap']}，按通道、卷積核及可整除長度分組，再做{typ}。",
        )
    if "kernel" in p:
        why = (
            "考慮誤差在不同時間的關係"
            if p["kernel"] == "time"
            else "只取各時間點本身的敏感度"
        )
        if not p["fraction"]:
            why = "以一般輸入統計作為相同更新次數的對照"
        return (
            "SS2D 時序校正",
            f"從 {p['parent'].upper()} 出發，{why}，時序校正比重 {pct(p['fraction'])}。",
        )
    if "second_order" in p:
        level = (
            "只看各輸入的能量"
            if p["second_order"] == "diagonal"
            else "考慮組內輸入的相關性"
        )
        return "可學步階與特徵校正", f"擬合步階 {p['steps']} 步，{level}。" + (
            "接著再修正跨組誤差。" if p["cross_groups"] else "保留組內結果。"
        )
    if "nonuniform" in p:
        profile = {
            "flat": "原圖和增強裁切各半",
            "focus": "重點位置占 75%，一般統計占 25%",
            "roll": "將重點位置循環移位，檢查對準位置有沒有幫助",
            "plain": "只用原始裁切",
            "aug": "只用增強裁切",
            "qkv": "按查詢、鍵和值的注意力用途分別校正，其他層用重點位置",
            "isolated": "只在查詢、鍵和值的投影按用途校正，其他層沿用一般統計",
        }[p["moments"]]
        shape = "非等距碼表" if p["nonuniform"] else "等距格"
        return "輸入特徵校正", f"{profile}。用{shape}調整權重與倍率，" + (
            "再做跨組誤差修正。" if p["cross_groups"] else "保留組內結果。"
        )
    if "configuration" in p:
        target, weight, gain, ridge = p["configuration"]
        what = {"qv": "查詢與格子向量", "v": "格子向量", "q": "查詢向量"}[target]
        w = "按候選格分數差加權" if weight == "margin" else "等權"
        return (
            "讀出向量校正",
            f"用 W8 校正{what}，{w}，修正強度 {pct(gain)}，正則係數 {ridge:g}。",
        )
    if k.startswith("z"):
        layers, kind, gain, bias = p["settings"]
        what = "、".join(
            {"p": "影像嵌入", "m": "中間投影", "o": "輸出投影"}[a] for a in layers
        )
        mode = "局部輸出" if kind == "local" else "殘差相加後的輸出"
        return (
            "Transformer 殘差校正",
            f"以 W8 的{mode}校正{what}，強度 {pct(gain)}，"
            + ("同時更新偏差。" if bias else "固定偏差。"),
        )
    if k.startswith("ss"):
        direction, gradient, out = p["settings"]
        layer = "方向與輸出" if direction and out else "方向" if direction else "輸出"
        return "SS2D 倍率訓練", f"更新{layer}投影倍率 {p['epochs']} 輪。" + (
            "保留後續位置的梯度。"
            if gradient or not direction
            else "截斷後續位置的梯度。"
        )
    score, weigh, more = p["objective"]
    loss = "配合選格機率蒸餾" if score else "以向量對齊為目標"
    if weigh:
        loss += "，依候選格的接近程度加權"
    if k.startswith("lt"):
        task = "更新讀出整數碼" + ("及選格器" if more else "")
    elif k.startswith("tb"):
        task = "從讀出反推 Transformer 倍率" + ("，包含 QKV 投影" if more else "")
    else:
        task = "聯合更新前三區的倍率" + (
            "，沿掃描序列反傳" if more else "，只對當步反傳"
        )
    return "量化感知訓練", f"{task}。共 {p['epochs']} 輪，{loss}。"


def catalog(tag):
    doc = read(ROOT / "docs" / (tag + "-adaptive-results.json"))
    folder = ROOT / "runs" / tag / "adaptive"
    ledgers = read(folder / "locked.json")["ledgers"]["dev"]
    use = defaultdict(set)
    for key, digest in ledgers.items():
        f = folder / "dev" / (key + ".json")
        if sha(f) != digest:
            raise ValueError("Input changed")
        r = read(f)
        methods = doc["methods"]
        parts = key.split("_")
        if any(methods[k]["sha256"] != r["bank_hashes"][k] for k in parts):
            raise ValueError(("Different calibration", key))
        if (
            "/".join(str(methods[m]["bits"]) for m in parts)
            != doc["development"][key]["bits"]
        ):
            raise ValueError(("Wrong bit labels", key))
        for z, m in r["policy"].items():
            use[m].add(z)
    output = []
    for k in sorted(use):
        spec = doc["methods"][k]
        bits = spec["bits"]
        p = spec.get("recipe", {})
        name, text = common(k, bits) or (yolo(k, p) if tag == "s16" else pose(k, p))
        output.append(
            {
                "method": k,
                "bits": bits,
                "category": name,
                "explanation": text,
                "regions": " ".join(sorted(use[k])),
                "parent": p.get("parent"),
                "fit_context": p.get("student"),
                "source_sha256": spec["sha256"],
            }
        )
    return output


if __name__ == "__main__":
    for tag, site in (("s16", Y), ("m04", M)):
        rows = catalog(tag)
        save_table(SHARE / site / "data/method-key.csv", rows)
        print(site, len(rows), "method IDs")
