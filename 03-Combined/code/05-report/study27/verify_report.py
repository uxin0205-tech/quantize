"""Independent, standard-library-only checks for the completed offline report."""

import base64
import csv
import hashlib
import io
import json
import math
from collections import Counter
from itertools import combinations, product
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

C = "03-Combined"
Y = "01-YOLO"
M = "02-MambaPose"
KEYS = ("1221", "1222", "1223")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def near(a, b, eps=1e-9):
    if not math.isclose(float(a), float(b), abs_tol=eps, rel_tol=0):
        raise ValueError(("Inconsistent numeric result", a, b))


def at(seq, prob):
    t = (len(seq) - 1) * prob
    k = math.floor(t)
    return seq[k] + (t - k) * (seq[min(k + 1, len(seq) - 1)] - seq[k])


def quantiles(seq, span, low, high):
    ordered = sorted(seq)
    p = (100 - float(span)) / 200
    near(at(ordered, p), low)
    near(at(ordered, 1 - p), high)


def records(b, n=None):
    rows = list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
    if n is not None and n != len(rows):
        raise ValueError(("Wrong row count", n, len(rows)))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError("Empty or ragged table")
    return rows


def by_id(rows, key):
    index = {r[key]: r for r in rows}
    if len(index) != len(rows) or "" in index:
        raise ValueError(("Repeated or missing entry", key))
    return index


def check_pairs(results, families, pairs):
    by = by_id(results, "id")
    base = int(by["w8-w8"]["bytes"])
    visited = set()
    for g in families:
        ids = g["members"].split(" | ")
        members = [by[k] for k in ids]
        if (
            len(members) != int(g["trials"])
            or any(x["family"] != g["family"] for x in members)
            or visited.intersection(ids)
            or (len(members) > 1 and sorted(x["seed"] for x in members) != list(KEYS))
        ):
            raise ValueError("Incomplete or duplicated method")
        visited.update(ids)
        for k in ("AP", "F1", "bytes"):
            if g[k]:
                near(mean(float(x[k]) for x in members), g[k])
        if g["bytes"]:
            b = float(g["bytes"])
            v = float(g["AP"])
            near(100 * (1 - b / base), g["saved_vs_dual_pct"])
            dominated = any(
                float(h["bytes"]) <= b
                and float(h["AP"]) >= v
                and (float(h["bytes"]) < b or float(h["AP"]) > v)
                for h in families
                if h["bytes"]
            )
            if g["nondominated"] != str(not dominated):
                raise ValueError("Wrong capacity frontier")
    if visited != set(by):
        raise ValueError("Missing method")
    for (a, b), r in zip(combinations(results, 2), pairs, strict=True):
        if a["id"] != r["left"] or b["id"] != r["right"]:
            raise ValueError("Unexpected order of paired contrasts")
        for k in ("AP", "F1"):
            near(float(a[k]) - float(b[k]), r[k])
            if not float(r[k + "_low"]) <= float(r[k + "_high"]):
                raise ValueError("Reversed interval")


def check_draws(rows, keys, base, source, value, lo, hi, span):
    if [int(r[base]) for r in rows] != list(range(10001)) or set(rows[0]) != {
        base,
        *keys,
    }:
        raise ValueError("Missing bootstrap columns or rows")
    for key in keys:
        x = source[key]
        near(rows[0][key], x[value])
        quantiles(
            [float(r[key]) for r in rows[1:]],
            float(x[span]) if isinstance(span, str) else span,
            x[lo],
            x[hi],
        )


def check_intervals(z, read_table):
    def draws(category, name):
        return records(z.read(category + "/audit/" + name + ".csv"), 10001)

    primary = by_id(
        [r for r in read_table(C, "contrasts") if r["primary"] == "True"], "draw_column"
    )
    if Counter(r["family"] for r in primary.values()) != {
        "yolo": 4,
        "mamba": 5,
        "combined.lsq4": 1,
        "combined.deployment": 1,
        "external": 1,
    }:
        raise ValueError("Wrong primary families")
    d = draws(C, "paired-draws")
    s = draws(C, "seed-draws")
    check_draws(d, primary, "draw", primary, "mean", "low", "high", "coverage_pct")
    estimates = by_id(read_table(C, "seed-sensitivity", 12), "comparison")
    for name, e in primary.items():
        if e["metric"] != "Pose AP":
            raise ValueError(e["metric"])
        block = [[float(r[name + "." + key]) for key in KEYS] for r in s]
        for i, (sample, a, b) in enumerate(zip(block, s, d, strict=True)):
            if str(i) != a["draw"]:
                raise ValueError("Draw order changed")
            near(sum(sample) / 3, b[name])
        for k, j in enumerate(KEYS):
            near(block[0][k], e[j])
            near((sum(block[0]) - block[0][k]) / 2, e["without_" + j])
        diag = estimates[name]
        near(e["mean"], diag["estimate"])
        # Fully expand the 27 orders as an independent check on the count matrix.
        orders = list(product(range(3), repeat=3))
        expanded = [(v[i] + v[j] + v[k]) / 3 for v in block[1:] for i, j, k in orders]
        quantiles(
            expanded,
            e["coverage_pct"],
            diag["images_plus_seed_weights_low"],
            diag["images_plus_seed_weights_high"],
        )
    corrections = {
        r["before"] + "_" + r["metric"]: r
        for r in read_table(Y, "calibration-differences", 4)
    }
    if len(corrections) != 4:
        raise ValueError("Calibration contrasts changed")
    check_draws(
        draws(Y, "calibration-draws"),
        corrections,
        "index",
        corrections,
        "difference",
        "lo9875",
        "hi9875",
        98.75,
    )


def check_evidence(z, read_table, read_json):
    kernels = read_json(C, "kernels")
    if kernels["summary"]["with_fp_opcode"] or kernels["ttir_ptx_with_float"]:
        raise ValueError("Unexpected inference operation")
    for name, h in kernels["files"].items():
        b = z.read(C + "/audit/instructions/" + name)
        if digest(b) != h:
            raise ValueError(name)
        if name == "coverage.csv":
            seen = Counter(r["set"] + "-" + r["model"] for r in records(b))
            if (
                seen != kernels["receipts"]
                or seen["COCO-m04"] != 180
                or seen["OCHuman-m04"] != 22
            ):
                raise ValueError("Kernel coverage changed")
    models = by_id(read_table(C, "integer-models"), "qms")
    for r in models.values():
        if (
            r["allow_float_escape"] != "False"
            or int(r["max_storage_bits"]) > 16
            or int(r["regions"]) != 4
            or len(r["policy"].split("/")) != 4
        ):
            raise ValueError("Storage classification changed")
    for r in read_table(C, "systems", 181):
        for prefix in ("s16", "m04"):
            stream = r[prefix + "_sha256"]
            if not stream:
                if r["type"] == "整數串接":
                    raise ValueError("Missing deployment record")
                continue
            m = models[stream]
            if (
                m["bytes"] != r[prefix + "_bytes"]
                or m["model"] != prefix
                or m["policy"] != r[prefix + "_bits"]
            ):
                raise ValueError("Different weight archive")
    if len({r["profile"] for r in read_table(C, "rom-profiles", 44)}) != 44:
        raise ValueError("Lookup bindings missing")
    jobs = read_table(C, "jobs", 215)
    raw = json.loads(z.read(C + "/audit/receipts.json"))
    for a, b in zip(jobs, raw, strict=True):
        if (
            a["task"] != b["task"]
            or a["sha256"] != b["sha256"]
            or a["status"] != "done"
        ):
            raise ValueError("Work receipt mismatch")
    if any(r["state"] != "done" for r in read_table(C, "calibration-jobs", 14)):
        raise ValueError("Unfinished calibration")
    if any(
        r["last_for_task"] == "True" and r["state"] != "complete"
        for r in read_table(C, "attempts")
    ):
        raise ValueError("Task has no successful completion")
    read_table(C, "instructions", 20)
    read_table(M, "ochuman", 22)


def check_transitions(root, sources, areas):
    for area in areas:
        folder = root / area / "data"
        info = json.loads((folder / "transitions.json").read_bytes())
        b = (folder / "transitions.csv").read_bytes()
        if (
            digest(b) != info["results"]
            or info["code"] != sources["study27/transitions.py"]
            or info["study"] != sources["study27/TRANSITIONS.md"]
        ):
            raise ValueError("Different change-of-code summary")
        a = Counter()
        seeds = set()
        metrics = (
            "n",
            "changed_codes",
            "changed_values",
            "both",
            "only_method",
            "only_control",
            "different_final_code",
            "toward",
            "closer",
            "farther",
        )
        for r in records(b, info["rows"]):
            seeds.add((r["tag"], r["seed"]))
            for c in (r["cell"], "all"):
                for k in metrics:
                    a[r["zone"], r["arm"], c, k] += int(r[k])
        totals = (
            {"neck": 7416064}
            if area == Y
            else {"backbone": 7490160, "ss2d": 3210240, "transformer": 2293760}
        )
        n = 15 if area == Y else 27
        changes = records(
            (folder / "changes.csv").read_bytes(), n // 3 * len(totals) * 5
        )
        seen = set()
        for r in changes:
            z, m, c = r["zone"], r["arm"], r["cell"]
            if (z, m, c) in seen or a[z, m, "all", "n"] != 3 * totals[z]:
                raise ValueError("Missing aggregated cell")
            seen.add((z, m, c))
            for k in metrics:
                if a[z, m, c, k] != int(r[k]):
                    raise ValueError("Inconsistent weight counts")
                if k != "n":
                    near(r[k + "_pct"], 100 * int(r[k]) / int(r["n"]))
            near(r["share_pct"], 100 * int(r["n"]) / (3 * totals[z]))
            if int(r["both"]) + int(r["only_control"]) != a[
                z, r["control"], c, "changed_codes"
            ] or int(r["only_method"]) + int(r["both"]) != int(r["changed_codes"]):
                raise ValueError("Incorrect overlap between changed codes")
        if len(seeds) != n or info["observations"] != sum(totals.values()) * n:
            raise ValueError("Wrong number of trained models")
        print(area, "權重換碼與數值變化已核對", n, "組。")


def check_thresholds(root, area, evidence=None):
    category = {"yolo": Y, "mamba": M}[area]
    folder = root / category
    rec = json.loads((folder / "data/thresholds.json").read_bytes())
    raw = (folder / "data/thresholds.csv").read_bytes()
    source = root / C / "code/02-comparisons"
    levels = [v / 100 for v in range(50, 100, 5)]
    if (
        rec["area"] != area
        or rec["rows"] != 420
        or rec["people"] != 6352
        or rec["oks"] != levels
        or rec["thresholds"] != digest(raw)
        or rec["figure"] != digest((folder / "figures/thresholds.svg").read_bytes())
        or any(
            rec[key] != digest((source / name).read_bytes())
            for key, name in (
                ("analysis", "thresholds.py"),
                ("design", "THRESHOLDS.md"),
                ("matching", "coverage.py"),
            )
        )
    ):
        raise ValueError("Changed threshold inputs")
    anchors = {}
    if evidence is not None:
        if digest(evidence) != rec["anchor"]:
            raise ValueError("Unmatched diagnostic")
        for row in json.loads(evidence)["comparisons"]:
            anchors[row["treatment"], row["baseline"], str(row["seed"])] = row
        if len(anchors) != 42:
            raise ValueError("Missing reference")
    pairs = {}
    for row in records(raw, 420):
        key = (row["treatment"], row["baseline"], row["seed"])
        point = pairs.setdefault(key, [])
        level = float(row["oks"])
        if level != levels[len(point)] or key[2] not in KEYS:
            raise ValueError("Repeated or missing threshold")
        cnt = {
            k: int(v)
            for k, v in row.items()
            if k not in ("treatment", "baseline", "seed", "oks")
        }
        if (
            any(not 0 <= v <= 6352 for k, v in cnt.items() if not k.startswith("net_"))
            or (area == "mamba" and (cnt["hit_new"] or cnt["hit_lost"]))
            or cnt["net_new"] != cnt["hit_new"] - cnt["hit_lost"]
            or cnt["net_common"]
            != cnt["improved_on_common"] - cnt["worsened_on_common"]
            or cnt["net_hits"] != cnt["net_new"] + cnt["net_common"]
            or cnt["net_hits"] != cnt["after"] - cnt["before"]
            or (
                point
                and any(
                    cnt[k] > point[-1][k]
                    for k in ("before", "after", "hit_new", "hit_lost")
                )
            )
            or (
                level == 0.75
                and anchors
                and any(
                    anchors[key][k] != v
                    for k, v in cnt.items()
                    if k not in ("after", "before")
                )
            )
        ):
            raise ValueError(("Inconsistent OKS diagnostic", key, level))
        point.append(cnt)
    if (
        len(pairs) != 42
        or any(len(v) != 10 for v in pairs.values())
        or set(Counter(k[:2] for k in pairs).values()) != {3}
    ):
        raise ValueError("Incomplete method comparisons")
    print(f"{category} 逐人診斷已核對 14 項對照、3 個種子與 10 個門檻。")


def check_bands(root, area, draw_bytes, score_bytes, points=None):
    region, size = {"yolo": (Y, 15), "mamba": (M, 27)}[area]
    folder = root / region / "data"
    data = (folder / "oks-bands.csv").read_bytes()
    receipt = json.loads((folder / "oks-bands.json").read_bytes())
    source = root / C / "code/02-comparisons"
    if (
        digest(data) != receipt["summary"]
        or digest(draw_bytes) != receipt["audit"]
        or digest(score_bytes) != receipt["scores"]
        or digest((source / "BANDS.md").read_bytes()) != receipt["plan"]
        or digest((source / "bands.py").read_bytes()) != receipt["code"]
        or receipt["group_size"] != size
        or receipt["seed"] != 1213
        or receipt["draws"] != 10000
    ):
        raise ValueError("Band source changed")
    scores = json.loads(score_bytes)
    ids = {(r["arm"], str(r["seed"])): r["code"] for r in scores["rows"]}
    table = records(data, size)
    by_key = {(r["arm"], r["metric"]): r for r in table}
    arms = sorted({r["arm"] for r in table})
    columns = {r["arm"] + "." + r["metric"] for r in table}
    trials = records(draw_bytes, 10001)
    if (
        len(arms) * 3 != size
        or len(columns) != size
        or set(trials[0]) != columns | {"draw"}
        or any(int(v["draw"]) != i for i, v in enumerate(trials))
    ):
        raise ValueError("Incomplete band diagnostics")
    high = [0.0] * 10000
    width = float(receipt["simultaneous_half_width"])
    for r in table:
        key = r["arm"] + "." + r["metric"]
        point = float(r["difference"])
        near(point, mean(float(r[s]) for s in KEYS))
        near(point, trials[0][key])
        near(point - width, r["sim_low"])
        near(point + width, r["sim_high"])
        values = [float(v[key]) for v in trials[1:]]
        quantiles(values, 95, r["low95"], r["high95"])
        high = [max(h, abs(x - point)) for h, x in zip(high, values, strict=True)]
    near(at(sorted(high), 0.95), width)
    for arm in arms:
        a, b, d = [by_key[arm, m] for m in ("loose", "strict", "strict_minus_loose")]
        ref = a["baseline"]
        if ref != b["baseline"] or ref != d["baseline"]:
            raise ValueError("Unpaired band")
        treatment = scores["effects"][arm + "-" + ref]
        for s, delta in zip(KEYS, treatment["seeds"], strict=True):
            near((float(a[s]) + float(b[s])) / 2, delta, 1e-7)
            near(float(b[s]) - float(a[s]), d[s])
            if points is not None:
                for row in (a, b):
                    metric = row["metric"]
                    near(
                        float(points[ids[arm, s]][metric])
                        - float(points[ids[ref, "None"]][metric]),
                        row[s],
                        1e-7,
                    )
        for v in trials:
            near(
                float(v[arm + ".strict"]) - float(v[arm + ".loose"]),
                v[arm + ".strict_minus_loose"],
            )
    print(f"{region} 正式 AP 的 {size} 項門檻比較與共同誤差半寬均已核對。")


def check_sides(root, z, read_table):
    effect = read_table(M, "paired-sides", 7)
    total = effect[0]
    source = root / M / "code/05-evaluation/ochuman/SIDES.md"
    if (
        digest(source.read_bytes()) != total["design_sha256"]
        or digest(z.read(f"{M}/audit/external.json")) != total["observations_sha256"]
    ):
        raise ValueError("Wrong paired-joint sources")
    sizes = {
        "全部": 5712,
        "肩": 1075,
        "肘": 1433,
        "腕": 1213,
        "髖": 752,
        "膝": 732,
        "踝": 507,
    }
    detail = read_table(M, "paired-side-counts", 42)
    matrix = {(r["part"], r["side"], r["seed"]): r for r in detail}
    if len(matrix) != 42 or {r["part"] for r in effect} != set(sizes):
        raise ValueError("Unexpected paired-joint groups")
    cols = ("both", "vector_only", "scale_only", "neither")
    for r in effect:
        part = r["part"]
        n = sizes[part]
        near(n, r["pairs"])
        near(n, int(r["visible_left"]) + int(r["visible_right"]))
        for side in ("visible", "occluded"):
            group = [matrix[part, side, k] for k in KEYS]
            for g in group:
                if (
                    int(g["pairs"]) != n
                    or sum(int(g[c]) for c in cols) != n
                    or any(int(g[c]) < 0 for c in cols)
                ):
                    raise ValueError("Broken paired-joint contingency table")
                if part == "全部":
                    for c in cols:
                        near(
                            g[c],
                            sum(
                                int(matrix[p, side, g["seed"]][c])
                                for p in sizes
                                if p != part
                            ),
                        )
            for mode in ("scale", "vector"):
                hits = sum(int(g["both"]) + int(g[mode + "_only"]) for g in group)
                near(r[side + "_" + mode], 100 * hits / (n * len(KEYS)))
            near(
                r[side + "_gain"],
                float(r[side + "_scale"]) - float(r[side + "_vector"]),
            )
        near(r["difference"], float(r["occluded_gain"]) - float(r["visible_gain"]))
    images = records(z.read(f"{M}/audit/paired-side-images.csv"), 2231)
    if [int(r["image_id"]) for r in images] != list(range(1, 2232)):
        raise ValueError("Unexpected matched image order")
    near(sum(int(r["pairs"]) for r in images), 5712)
    near(sum(int(r["pairs"]) > 0 for r in images), 1924)
    near(total["images"], 1924)
    near(total["people"], 2613)
    for side in ("visible", "occluded"):
        for k in KEYS:
            row = matrix["全部", side, k]
            values = [int(r[f"{side}_{k}"]) for r in images]
            if any(
                abs(v) > int(r["pairs"]) for v, r in zip(values, images, strict=True)
            ):
                raise ValueError("Matched net count exceeds number of pairs")
            near(sum(values), int(row["scale_only"]) - int(row["vector_only"]))
    sample = records(z.read(f"{M}/audit/paired-side-draws.csv"), 10000)
    if [int(v["draw"]) for v in sample] != list(range(1, 10001)):
        raise ValueError("Missing paired-joint resamples")
    quantiles(
        [float(v["difference"]) for v in sample], 95, total["low95"], total["high95"]
    )
    print("OCHuman 同人左右關節共 5,712 對，已核對逐種子命中數、逐圖差值與配對區間。")


def check_starts(z, read_table, runs):
    rows = by_id(read_table(C, "starting-points", 8), "contrast")
    recorded = digest(z.read(C + "/design/STARTS.md"))
    ap = by_id(runs, "id")
    draws = records(z.read(C + "/audit/starting-draws.csv"), 10001)

    def measure(r, s):
        y0, yt, y1 = (float(r[k + "-w6467"]) for k in ("ynlsq4", "compact", "n27j" + s))
        u0, d0, u1, d1 = (
            float(r["compact-" + k])
            for k in ("lsq4", "mstart", "p27uj" + s, "p27dm" + s)
        )
        return {
            "Y0": yt - y0,
            "YU": y1 - y0,
            "Y1": y1 - yt,
            "M0": d0 - u0,
            "MU": u1 - u0,
            "MD": d1 - d0,
            "M1": d1 - u1,
            "CHANGE": (d1 - d0) - (u1 - u0),
        }

    for k, v in draws[0].items():
        if k != "draw":
            near(v, ap[k]["AP"], 1.0e-7)
    vals = {k: [] for k in rows}
    maxima = []
    for i, r in enumerate(draws):
        if int(r["draw"]) != i:
            raise ValueError("Mismatched bootstrap order")
        each = {s: measure(r, s) for s in KEYS}
        for k in rows:
            vals[k].append(sum(each[s][k] for s in KEYS) / len(KEYS))
            if i == 0:
                for s in KEYS:
                    near(rows[k][s], each[s][k])
        if i:
            maxima.append(max(abs(a[-1] - a[0]) for a in vals.values()))
    width = at(sorted(maxima), 0.95)
    for k, r in rows.items():
        if recorded != r["design"]:
            raise ValueError("Changed starting point comparison")
        value = vals[k][0]
        near(r["estimate"], value)
        near(r["radius"], width)
        near(r["low"], value - width)
        near(r["high"], value + width)
        quantiles(vals[k][1:], 95, r["unadjusted_low"], r["unadjusted_high"])
    print("已重算補訓前後的 8 項差值與共同誤差半寬。")


def check_allocation(raw, table, runs, initial=False):
    """Check group coverage, measured bytes and AP intervals without NumPy."""
    data = records(raw, 10001)
    if [int(x["draw"]) for x in data] != list(range(10001)):
        raise ValueError("Allocation draws are out of sequence")
    by_model = by_id(table, "model")
    if set(data[0]) != set(by_model) | {"draw"}:
        raise ValueError("Missing allocation draws")
    b = by_id(runs, "id")["yfour-w6467"]
    targets = [
        x
        for x in runs
        if x["det"] == "compact" and x["m04_bits"] in ("4/4/4/7", "4/4/4/8")
    ]
    if (
        len(targets) != (19 if initial else 46)
        or b["s16_bits"] != "4/4/4/4"
        or b["m04_bits"] != "6/4/6/7"
        or not 18000000 <= int(b["bytes"]) < 19000000
    ):
        raise ValueError("Incorrect allocation comparator")
    if set(by_model) != {r["family"].split(" / ")[1] for r in targets}:
        raise ValueError("Allocation coverage mismatch")
    phases = {"第一階段": 19}
    if not initial:
        phases["格寬實驗"] = 9
    if Counter(r["stage"] for r in table) != phases:
        raise ValueError("Missing allocation group")
    for stage in phases:
        columns = [k for k, r in by_model.items() if r["stage"] == stage]
        center = {k: float(data[0][k]) for k in columns}
        maxima = sorted(
            max(abs(float(row[k]) - center[k]) for k in columns) for row in data[1:]
        )
        radius = at(maxima, 0.95)
        for k in columns:
            r = by_model[k]
            cases = [x for x in targets if x["family"] == "compact / " + k]
            expected = 3 if stage == "格寬實驗" else 1
            if (
                len(cases) != expected
                or int(r["trials"]) != expected
                or r["versus"] != b["id"]
                or sorted(r["members"].split(" | ")) != sorted(x["id"] for x in cases)
                or {x["m04_bits"] for x in cases} != {r["bits"]}
                or {x["mamba"] for x in cases} != {r["name"]}
                or any(x["s16_bits"] != "6/4/6/6" for x in cases)
            ):
                raise ValueError(("Changed allocation models", k))
            sizes = [int(x["bytes"]) for x in cases]
            if not 18000000 <= min(sizes) <= max(sizes) < 19000000:
                raise ValueError("Different capacity range")
            near(min(sizes), r["min_bytes"])
            near(max(sizes), r["max_bytes"])
            near(mean(sizes), r["bytes"], 1e-7)
            near(b["bytes"], r["base_bytes"])
            near(mean(sizes) - int(b["bytes"]), r["extra_bytes"], 1e-7)
            ap = mean(float(x["AP"]) for x in cases)
            near(ap, r["AP"])
            near(b["AP"], r["base_AP"])
            near(ap - float(b["AP"]), center[k])
            near(center[k], r["difference"])
            near(radius, r["radius"])
            near(center[k] - radius, r["sim_low"])
            near(center[k] + radius, r["sim_high"])
            quantiles([float(row[k]) for row in data[1:]], 95, r["low95"], r["high95"])
    print(
        f"已核對容量和訓練分組，重算 {len(by_model)} 組與全區 T4 YOLO 的差值及共同區間。"
    )


def check(root, page):
    combined = root / C
    data = combined / "data"

    def entry(area, filename):
        return root / area / "data" / ("1227" if area == C else "") / filename

    def read_table(area, name, n=None):
        return records(entry(area, name + ".csv").read_bytes(), n)

    def read_json(area, name):
        return json.loads(entry(area, name + ".json").read_bytes())

    report = json.loads((data / "validation.json").read_bytes())
    with ZipFile(data / "study.zip") as z:
        for key in ("AP", "QAT", "effects"):
            if digest((data / (key + ".csv")).read_bytes()) != report[key]:
                raise ValueError("Wrong summary table")
        for path in z.namelist():
            parts = path.split("/")
            if (
                len(parts) == 3
                and parts[1] == "1227"
                and entry(parts[0], parts[2]).read_bytes() != z.read(path)
            ):
                raise ValueError(("Changed public table", path))
        ap = by_id(records((data / "AP.csv").read_bytes(), 181), "id")
        q = records((data / "QAT.csv").read_bytes(), 75)
        if len(by_id(q, "score_id")) != 75:
            raise ValueError("Repeated training")
        for r in q:
            c = float(ap[r["score_id"]]["Pose_AP"])
            near(c, r["Pose_AP"])
            near(c - float(ap[r["control_id"]]["Pose_AP"]), r["delta_AP"])
        comparison = read_json(C, "comparison")
        runs = read_table(C, "systems", 181)
        replay = read_table(C, "replay", 203)
        saved = {(r["set"], r["id"]): r for r in replay}
        if len(saved) != 203 or Counter(r["set"] for r in replay) != {
            "COCO": 181,
            "OCHuman": 22,
        }:
            raise ValueError("Expected two separate, complete replay populations")
        for r in runs + read_table(M, "ochuman", 22):
            site = "COCO" if "family" in r else "OCHuman"
            key = r["id"] if site == "COCO" else r["det"] + "-" + r["pose"]
            rec = saved[site, key]
            reference = key == "reference"
            for k in ("AP", "AP50", "AP75", "AR", "boxes", "images"):
                near(r[k], rec[k])
            if (
                int(rec["joints_from_integer"])
                != (0 if reference else 17 * int(r["boxes"]))
                or int(rec["chunks"])
                != (0 if reference else math.ceil(int(r["boxes"]) / 512))
                or rec["code"]
                != digest((combined / "code/01-pipeline/replay.py").read_bytes())
                or (
                    site == "OCHuman"
                    and (rec["matches"] != r["matches"] or rec["record"] != r["proof"])
                )
            ):
                raise ValueError(("Different CPU replay", site, key))
        for r in runs:
            a = ap[r["id"]]
            near(a["Pose_AP"], r["AP"])
            near(a["F1"], r["F1"])
            if a["boxes"] != r["boxes"] or a["images"] != "5000":
                raise ValueError("Inputs changed")
        for f, h in comparison["sha256"].items():
            path = (
                C
                + ("/1227/" if f in ("systems.csv", "families.csv") else "/audit/")
                + f
            )
            if digest(z.read(path)) != h:
                raise ValueError("Changed paired comparison")
        check_pairs(
            runs,
            read_table(C, "families", 99),
            records(z.read(C + "/audit/pairwise.csv"), 16290),
        )
        check_intervals(z, read_table)
        check_evidence(z, read_table, read_json)
        check_sides(root, z, read_table)
        check_starts(z, read_table, runs)
        check_allocation(
            z.read(C + "/audit/allocation-draws.csv"),
            read_table(C, "allocation", 28),
            runs,
        )
        points = by_id(read_table(C, "oks-ap", 181), "id")
        for key, r in points.items():
            raw = saved["COCO", key]
            if raw["matches"] != r["matches"]:
                raise ValueError("Different COCO matches")
            for k in ("AP", "AP50", "AP75"):
                near(r[k], raw[k], 1e-7)
            values = [float(r[f"AP{t}"]) for t in range(50, 100, 5)]
            near(mean(values[:5]), r["loose"])
            near(mean(values[5:]), r["strict"])
            near(mean(values), r["AP"], 1e-7)
        for region, area in ((Y, "yolo"), (M, "mamba")):
            check_thresholds(root, area, z.read(f"{region}/audit/coverage-{area}.json"))
            check_bands(
                root,
                area,
                z.read(f"{region}/audit/official-oks-draws.csv"),
                z.read(f"{region}/audit/{area}.json"),
                points,
            )
        book = z.read("study.xlsx")
        if (
            book != (combined / "study.xlsx").read_bytes()
            or base64.b64encode(book) not in page
        ):
            raise ValueError("Workbook not synchronized")
        with ZipFile(io.BytesIO(book)) as excel:
            if excel.testzip():
                raise ValueError("Damaged Excel file")
            for file in excel.namelist():
                ET.fromstring(excel.read(file))
    print(
        "核對 181 筆 COCO、75 次 QAT、22 筆遮擋評分及 16,290 組配對，已重算 12 項主要和 4 項補測的區間。"
    )
