"""Shared labels and evidence tables used by the offline reader and the paper figures."""

import statistics
from collections import Counter

from final06.protocol import BASE, ROOT, read, sha

from . import prior, trade
from .design import BITS, COLUMNS, OUT, VIEWS, Z
from .plan import frozen

PUBLIC = ROOT.parents[1]
Y = "01-YOLO"
C = "03-Combined"
FOLDER = "data/stepwise"
ZONE = ("骨幹", "融合區", "人框頭", "球類頭")
ROUTE = {"free": "自由比較", "balanced": "固定 7/4/7/7", "compact": "固定 6/4/6/6"}
MODE = {
    "original": "原動態 A8",
    "routes": "跨層 A8",
    "full": "中間特徵 A8",
    "signs": "中間特徵 A8 加雙符號",
}
HEADERS = (
    "球 AP",
    "球 F1",
    "球棒 AP",
    "球棒 F1",
    "端點命中率",
    "人框 AP",
    "MLB 球 AP",
    "MLB 球 F1",
)
LABELS = dict(zip(COLUMNS, HEADERS, strict=True))
PREVIOUS = {
    "w8": "全 W8",
    "balanced": "先前 7/4/7/7",
    "compact": "先前 6/4/6/6",
    "r27b": "重校正 7/4/7/7",
    "r27c": "重校正 6/4/6/6",
}
M = {
    "exact": (
        "Exact",
        "整層三元",
        "整個矩陣共用尺度，依權重大小排序，搜尋能使平方誤差最小的非零集合，再取整數可用的尺度。",
    ),
    "paper": (
        "Paper",
        "門檻三元",
        "整層以平均絕對權重的 0.7 倍做門檻，保留大權重的正負號。",
    ),
    "filter": (
        "Filter",
        "逐通道三元",
        "每個輸出通道分開定尺度與門檻，門檻為通道平均絕對權重的 0.75 倍。",
    ),
    "group": (
        "Group",
        "分組三元",
        "每一小組獨立搜尋非零權重數與共用尺度，減少大數值牽動其他通道的現象。",
    ),
    "aware": (
        "Aware",
        "輸入感知三元",
        "以全圖和物件附近的輸入統計，調整組內的負、零、正三個碼值選擇與尺度。",
    ),
    "quad": (
        "Quad",
        "四階碼表",
        "每區從權重分布學四個不同的整數碼值，含零。用和 Aware 相同的輸入統計調整各組。",
    ),
    "trif": (
        "Tri+",
        "三元加補償",
        "從 Aware 出發，加入全圖和物件附近等權的跨組補償。仍只允許 −1、0、+1。",
    ),
    "t2": (
        "T2",
        "四階加補償",
        "從 Quad 出發，使用與 Tri+ 相同的跨組補償。和 Tri+ 同為 2 bit。",
    ),
    "w": ("W", "等距", "每組自行定尺度，把權重對到最近的等距整數。W8 沿用部署基準。"),
    "lsq": (
        "LSQ",
        "學習步階",
        "固定模型權重，以輸入能量加權誤差訓練等距尺度 24 步。每組保留取整後誤差較小的步階。",
    ),
    "sd": ("SD", "二次冪", "可用碼值為零與帶正負號的二次冪，依平方誤差搜尋尺度。"),
    "lssd": (
        "LSSD",
        "二次冪加學習步階",
        "固定二次冪碼值，使用和 LSQ 相同的 24 步尺度擬合。",
    ),
    "g": ("G", "全圖選碼", "保留等距步階，以全圖輸入的組內相關性重選權重碼值。"),
    "f": (
        "F",
        "物件加權選碼",
        "保留等距步階，全圖和物件附近各占一半，用組內相關性重選碼值。",
    ),
    "j": ("J", "聯合選碼與尺度", "與 F 使用相同的兩種輸入，讓每組碼值和尺度一起調整。"),
    "h": (
        "H",
        "等距加混合補償",
        "從 J 出發，以全圖與物件附近各半的統計，允許不同組的誤差互相補償。",
    ),
    "p": ("C", "等距加全圖補償", "從 G 出發，用全圖統計調整跨組誤差與步階。"),
    "n": (
        "N",
        "非等距碼表",
        "每區從權重分布學一張非等距碼表，再用全圖與物件附近的輸入統計調整組內碼值和尺度。",
    ),
    "l": ("L", "碼表加全圖補償", "從 N 出發，跨組補償時只看全圖。"),
    "t": (
        "T",
        "碼表加混合補償",
        "從 N 出發，跨組補償時讓全圖與物件附近各占一半，降低輸出誤差。",
    ),
}


def symbol(m):
    return m if m in M else m.rstrip("0123456789")


def label(m):
    family = symbol(m)
    if family in M:
        return M[family][0] + m[len(family) :]
    return m.upper()


def config(key):
    return " / ".join(label(m) for m in key.split("_"))


def legend():
    return {
        m: [label(m), b, *M[symbol(m)][1:]]
        for m, b in {**BITS, "trif": 2, "t2": 2}.items()
    }


def measurements(name):
    scores = {}
    for v in VIEWS:
        path = OUT / v / (name + ".json")
        if not path.is_file():
            path = OUT / "matched" / v / path.name
        scores[v] = read(path)["metrics"]
    return scores


def codebooks():
    books = {}
    for b in range(3, 8):
        tables = [
            read(OUT / "bank" / f"v{p}{b}" / "spec.json")["codebook"] for p in "nlt"
        ]
        if not (tables[0] == tables[1] == tables[2]):
            raise ValueError(("Different alphabets", b))
        books[str(b)] = tables[0]
    return books


def region_stats():
    block = read(OUT / "diagnostics.json")
    if block["calibration"] != sha(OUT / "calibration.json"):
        raise ValueError("Different quantization bank")
    stats = block["source"]
    result = {}
    for z in Z:
        group = {k: s for k, s in stats.items() if s["zone"] == z}
        n = sum(x["n"] for x in group.values())

        def ratio(field, group=group):
            return sum(x[field] for x in group.values()) / sum(
                x["energy"] for x in group.values()
            )

        methods = {}
        for m, rows in block["methods"].items():

            def med(prefix, rows=rows, group=group):
                return statistics.median(
                    100 * rows[k][prefix + "sse"] / s[prefix + "energy"]
                    for k, s in group.items()
                    if s[prefix + "energy"] > 0
                )

            methods[m] = {
                "zero": 100 * sum(rows[k]["zeros"] for k in group) / n,
                "positive": 100 * sum(rows[k]["positive"] for k in group) / n,
                "erased": sum(rows[k]["erased"] for k in group),
                "error": med(""),
                "global_error": med("global_"),
                "roi_error": med("roi_"),
            }
        result[z] = {
            "n": n,
            "layers": len(group),
            "active": sum(s["active_channels"] for s in group.values()),
            "top": 100 * ratio("top_energy"),
            "hist": [100 * c / n for c in block["hist"][z]],
            "spans": sorted({x["group_span"] for x in group.values()}),
            "methods": methods,
        }
    return result


def primary(steps, sizes):
    result = []
    for track, seq in steps.items():
        for i, s in enumerate(seq):
            rows = []
            for j, r in enumerate([s["control"], *s["ranking"]]):
                m = r["method"]
                k = r["key"]
                capacity = sizes[k]
                if (
                    r["model_bytes"] != capacity["raw"]
                    or r["payload"] != capacity["payload"]
                ):
                    raise ValueError("Mismatched compressed file")
                row = dict(
                    rank=j,
                    within=sum(u["bits"] == r["bits"] for u in s["ranking"][:j])
                    if j
                    else 0,
                    method=m,
                    bits=r["bits"],
                    key=k,
                    score=r["score"],
                    dev_loss=r["dev"],
                    mirror_loss=r["mirror"],
                    raw=capacity["raw"],
                    bytes=capacity["bytes"],
                    **measurements(k),
                )
                rows.append(row)
            result.append(
                {
                    "track": track,
                    "stage": i + 1,
                    "zone": Z[i],
                    "start": s["start"],
                    "winner": s["winner"],
                    "rows": rows,
                }
            )
    return result


def matched(sizes):
    items = read(OUT / "matched/complete.json")["rows"]
    output = []
    for item in items:
        k = item["key"]
        r = {s: v for s, v in item.items() if s not in ("raw", "dev", "mirror")}
        r.update(
            raw=sizes[k]["raw"],
            bytes=sizes[k]["bytes"],
            dev_loss=item["dev"],
            mirror_loss=item["mirror"],
            **measurements(k),
        )
        output.append(r)
    return output


def activation(plan):
    f = OUT / "activation"
    proof = read(f / "complete.json")
    if proof["identity"]["plan"] != sha(OUT / "formal-plan.json"):
        raise ValueError("Wrong activation experiment")
    rows = []
    for name, digest in proof["runs"].items():
        p = f / (name + ".json")
        r = read(p)
        if digest != sha(p) or r["identity"] != proof["identity"]:
            raise ValueError("Changed activation report")
        nodes = [n for n in r["fixture"]["audit"] if n["route"]]
        rows.append(
            {
                "mode": r["mode"],
                "key": r["key"],
                "nodes": nodes,
                "dev": r["dev"]["metrics"],
                "mirror": r["mirror"]["metrics"],
            }
        )
    if len(rows) != 2 * len(plan["activation"]):
        raise ValueError("Incomplete activation pass")
    return rows


def t_bands(steps):
    """Intersect the linear inequalities for T being a minimum, including ties."""
    bands = []
    for step in steps[:4]:
        for bits in range(3, 8):
            group = [r for r in step["rows"][1:] if r["bits"] == bits]
            t = next(r for r in group if r["method"] == f"t{bits}")
            lo, hi = 0.0, 1.0
            for r in group:
                # T - challenger = (1-alpha) * mirror_gap + alpha * dev_gap.
                a = t["mirror_loss"] - r["mirror_loss"]
                b = t["dev_loss"] - r["dev_loss"]
                if min(a, b) > 0:
                    lo, hi = 1.0, 0.0
                    break
                if a > 0:
                    lo = max(lo, a / (a - b))
                elif b > 0:
                    hi = min(hi, a / (a - b))
            interval = [lo, hi] if lo <= hi else []
            bands.append(
                {
                    "stage": step["stage"],
                    "bits": bits,
                    "range": interval,
                    "rank": t["within"],
                    "delta": t["score"] - group[0]["score"],
                }
            )
    return bands


def summary():
    steps = frozen()
    sizes = read(OUT / "sizes.json")
    seq = primary(steps, sizes)
    pairs = matched(sizes)
    outcomes = read(OUT / "outcomes.json")
    plan = read(OUT / "formal-plan.json")
    if outcomes["plan"] != sha(OUT / "formal-plan.json") or outcomes["ap_sha"] != sha(
        OUT / "paired.npz"
    ):
        raise ValueError("Unverified outcomes")
    original = {r["key"] for s in seq for r in s["rows"]}
    extra = {r["key"] for r in pairs} - original
    if set(sizes) != original | extra:
        raise ValueError("Different set of measured weights")
    subset = read(OUT / "sensitivity/complete.json")
    if subset["locked"] != sha(OUT / "locked.json") or subset["pairs"] != sha(
        OUT / "sensitivity/duplicates.json"
    ):
        raise ValueError("Sensitivity analysis does not match selection")
    repeated = {}
    for tag in plan["models"]:
        record = read(OUT / "sensitivity/formal" / (tag + ".json"))
        if (
            record["n"] != 670
            or record["sports"] != sha(OUT / "baseball" / (tag + ".json"))
            or record["pairs"] != subset["pairs"]
        ):
            raise ValueError("Changed deduplicated predictions")
        repeated[tag] = record["metrics"]
    fields = measurements(BASE)
    trial = OUT / "budget"
    grid = read(trial / "grid.json")
    done = read(trial / "complete.json")
    if (
        plan["trade"] != sha(trial / "complete.json")
        or done["grid"] != sha(trial / "grid.json")
        or grid["offers"] != trade.select(grid["rows"], grid["w8"])
    ):
        raise ValueError("Missing or changed budget selection")
    for c in grid["offers"]:
        if c["key"]:
            tag = plan["budget"][c["id"]]
            r = outcomes["results"][tag]
            if (
                r["key"] != c["key"]
                or done["chosen"][c["key"]]["package"]["qms"] != r["qms"]
            ):
                raise ValueError("Budget reference is not the same QMS")
    return dict(
        budget=dict(
            **grid,
            layout=read(trial / "design.json")["layout"],
            trunks=read(trial / "trunks.json"),
            tags=plan["budget"],
            axis=read(trial / "axes.json")["sources"],
        ),
        activation_parent=plan["activation_parent"],
        operating=trade.operating_points(outcomes["results"], COLUMNS),
        previous_qat=prior.audit(outcomes["results"]["w8"]),
        legend=legend(),
        names=ZONE,
        ids=Z,
        labels=LABELS,
        tracks=ROUTE,
        modes=MODE,
        previous=PREVIOUS,
        splits=read(OUT / "splits.json"),
        subset=subset["results"],
        unique=repeated,
        baseline=fields,
        regions=region_stats(),
        books=codebooks(),
        steps=seq,
        bands=t_bands(seq),
        matched=pairs,
        history=activation(plan),
        primary=len(original),
        extra=len(extra),
        **outcomes,
    )


def finalist(data, track="free"):
    return next(
        c["tag"] for c in data["comparisons"] if c["kind"] == track and c["region"] == 4
    )


def condition(point):
    return (
        f"退步 ≤ {point['peak']:g} 點"
        if "peak" in point
        else "容量 ≤ W8 × " + {"size23": "2/3", "size34": "3/4"}[point["id"]]
    )


def displayed(d, tag):
    return PREVIOUS[tag] if tag in PREVIOUS else config(d["results"][tag]["key"])


def t_counts(data):
    results = Counter()
    for step in data["steps"][:4]:
        for r in step["rows"][1:]:
            if r["method"].startswith("t") and r["bits"] in range(3, 8):
                results["cells"] += 1
                results["first"] += r["within"] == 1
                peers = [p for p in step["rows"][1:] if p["bits"] == r["bits"]]
                best = min(p["score"] for p in peers)
                results["ties"] += (
                    sum(abs(p["score"] - best) < 1e-12 for p in peers) > 1
                    and r["score"] == best
                )
                results["min"] += r["score"] == best
    return dict(results)
