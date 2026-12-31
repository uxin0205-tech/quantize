"""Offline validation of measured choices and paired AP estimates. Standard library only."""

import csv
import functools
import hashlib
import importlib.util
import json
import math
import operator
import statistics
import struct
import zipfile
from collections import Counter
from pathlib import Path


def check(value, what):
    if not value:
        raise ValueError(("YOLO 逐區評估未通過", what))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def close(a, b):
    return abs(a - b) < 1e-9


def percentile(sorted_values, p):
    index = (len(sorted_values) - 1) * p
    lo = math.floor(index)
    return sorted_values[lo] + (sorted_values[math.ceil(index)] - sorted_values[lo]) * (
        index - lo
    )


def verify_trade(rootcode, d, get, signature, raw):
    plan = get("budget/design")
    formal = get("formal-plan")
    for f, k in (("trade", "rules"), ("budget", "engine"), ("capacity", "packing")):
        check(digest((rootcode / (f + ".py")).read_bytes()) == plan[k], f)
    spec = importlib.util.spec_from_file_location("trade", rootcode / "trade.py")
    trade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trade)
    cfg = get("design")["design"]
    steps = {t: [get(f"decisions/{t}-{i}") for i in range(1, 5)] for t in cfg["tracks"]}
    sizes = get("sizes")
    layout = trade.candidates(steps, sizes)
    check(
        layout == plan["layout"] == d["budget"]["layout"]
        and plan["locked"] == signature("locked")
        and plan["protocol"] == json.loads(json.dumps(trade.criterion())),
        "容量候選與門檻",
    )
    first = get("budget/trunks")
    axes = get("budget/axes")
    grid = get("budget/grid")
    done = get("budget/complete")
    check(
        first["protocol"] == signature("budget/design")
        and axes["trunks"] == signature("budget/trunks")
        and grid["axes"] == signature("budget/axes")
        and done["grid"] == signature("budget/grid")
        and formal["trade"] == signature("budget/complete"),
        "容量選擇順序",
    )
    check(
        first == d["budget"]["trunks"]
        and all(d["budget"][k] == v for k, v in grid.items())
        and formal["budget"] == d["budget"]["tags"],
        "容量摘要",
    )
    data = {}
    pairs = {}
    reference = "w8_w8_w8_w8"
    for key, sources in axes["sources"].items():
        data[key] = {}
        for view in ("dev", "mirror"):
            path = view + "/" + key
            if path + ".json" not in raw:
                path = "budget/" + path
            one = get(path)
            check(
                signature(path) == sources[view]
                and one["experiment"] == key
                and one["identity"] == get("screen")
                and one["view"] == view
                and one["data"] == get(view + "/" + reference)["data"],
                path,
            )
            metrics = one["metrics"]
            data[key][view] = metrics
            for k, x in metrics.items():
                a, b, p, q = key.split("_")
                h = (view, a, b, p if k == "person_AP" else q, k)
                check(pairs.setdefault(h, x) == x, (key, k))
    check(
        axes["sources"] == d["budget"]["axis"]
        and grid["w8"] == sizes[reference]["bytes"] == d["results"]["w8"]["bytes"],
        "分支來源",
    )

    def audit(row, a, b):
        key = row["key"]
        qms = get("budget/qms/" + key)
        check(
            row["bytes"] == qms["bytes"]
            and row["qms"] == qms["qms"]
            and qms["key"] == key,
            key,
        )
        if key in sizes:
            check(row["qms"] == sizes[key]["qms"], key)
        mix = trade.combine(data[a], data[b])
        # Check all eight weighted shortfalls independently of the ranking function.
        losses = {
            k: sum(
                w * max(0, data[reference][v][k] - mix[v][k])
                for v, w in (("dev", 0.65), ("mirror", 0.35))
            )
            for k in cfg["columns"]
        }
        check(
            close(row["peak"], max(losses.values()))
            and close(losses[row["weak"]], row["peak"]),
            key,
        )
        check(close(trade.evaluate(mix, data[reference])["score"], row["score"]), key)
        return mix

    check([r["key"] for r in first["rows"]] == layout["trunks"], "前段覆蓋")
    for row in first["rows"]:
        audit(row, row["key"], row["key"])
    proposed = trade.axes(layout, first["rows"])
    check(all(first[k] == v for k, v in proposed.items()), "前段名次")
    inputs = trade.sources(layout, proposed)
    check(
        inputs == {r["key"]: r["inputs"] for r in grid["rows"]}
        and len(inputs) == len(grid["rows"]) == axes["paired"],
        "分支交叉組合",
    )
    selected = {c["key"] for c in grid["offers"] if c["key"]}
    check(
        selected == set(done["chosen"])
        and grid["offers"] == trade.select(grid["rows"], grid["w8"])
        and grid["front"] == trade.frontier(grid["rows"]),
        "Pareto 前緣",
    )
    for r in grid["rows"]:
        k = r["key"]
        combined = audit(r, *inputs[k])
        if k in selected:
            entry = done["chosen"][k]
            check(entry["package"] == get("budget/qms/" + k), k)
            for view in combined:
                name = "budget/repeat/" + view + "/" + k
                check(
                    entry["replay"][view] == signature(name)
                    and get(name)["metrics"] == combined[view]
                    and get(name)["one_class"]["sha256"] == entry["package"]["payload"],
                    k,
                )
    for c in grid["offers"]:
        if c["key"]:
            r = d["results"][formal["budget"][c["id"]]]
            check(
                r["key"] == c["key"]
                and r["qms"] == done["chosen"][c["key"]]["package"]["qms"],
                c,
            )
    check(
        d["operating"] == trade.operating_points(d["results"], cfg["columns"]),
        "正式結果容量門檻",
    )
    check(
        formal["activation_parent"] == d["activation_parent"]
        and all(
            d["results"][tag]["qms"] == d["results"][formal["activation_parent"]]["qms"]
            for tag in formal["activation"]
        ),
        "固定權重比較特徵",
    )


def audit_prior(d, get):
    check(set(d["previous_qat"]) == set("swjpr"), "融合訓練對照")
    ref = d["results"]["w8"]
    current = get("pose/w8")
    for name, q in d["previous_qat"].items():
        for seed, r in zip((1221, 1222, 1223), q["rows"], strict=True):
            tag = f"n27{name}{seed}"
            prefix = f"previous_qat/{tag}/"
            model, det, person, pose, sports = (
                get(prefix + k)
                for k in ("deployment", "detection", "person", "pose", "sports")
            )
            check(
                tag == r["tag"] == pose["s16"]
                and model["qms"] == sports["qms"] == det["qms"]
                and model["bytes"] == r["bytes"]
                and det["boxes_sha256"] == person["source_sha"]
                and pose["m04"] == "w6467"
                and pose["source"] == current["source"]
                and pose["qms"] == current["qms"]
                and pose["scores"]["AP"] == r["pose_AP"],
                tag,
            )
            b, m = sports["bbat"], sports["mlb"]
            observed = {
                "ball_AP": 100 * b["ball_ap"]["AP50_95"],
                "ball_F1": 100 * b["ball"]["f1"],
                "bat_AP": 100 * b["bat_ap"]["AP50_95"],
                "bat_F1": 100 * b["bat"]["f1"],
                "endpoints": 100 * b["points"]["point10"] / b["points"]["visible"],
                "mlb_AP": 100 * m["ball_ap"]["AP50_95"],
                "mlb_F1": 100 * m["ball"]["f1"],
                "person_AP": person["result"]["AP"],
            }
            loss = max(0, *(ref[k] - v for k, v in observed.items()))
            check(
                all(close(r[k], v) for k, v in observed.items())
                and close(r["peak"], loss)
                and r["ok"] == (70.941 - r["pose_AP"] <= 0.5 and loss <= 1.5),
                tag,
            )
        ap = [r["pose_AP"] for r in q["rows"]]
        check(
            close(statistics.mean(ap), q["pose_AP"])
            and close(statistics.stdev(ap), q["sd"])
            and q["ok"] == sum(r["ok"] for r in q["rows"]),
            name,
        )


def verify(root):
    folder = root / "01-YOLO/data/stepwise"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for file, value in manifest.items():
        path = Path(file)
        check(not path.is_absolute() and ".." not in path.parts, file)
        check(digest((root / file).read_bytes()) == value, file)
    with zipfile.ZipFile(folder / "evidence.zip") as bundle:
        check(len(set(bundle.namelist())) == len(bundle.namelist()), "資料包重複檔案")
        raw = {n: bundle.read(n) for n in bundle.namelist()}
    expected = {n: digest(v) for n, v in raw.items() if n != "SHA256SUMS"}
    check(
        {r[66:]: r[:64] for r in raw["SHA256SUMS"].decode().splitlines()} == expected,
        "資料包雜湊",
    )

    def get(file):
        return json.loads(raw[file + ".json"])

    def signature(file):
        return expected[file + ".json"]

    d = get("report")
    spec = get("design")["design"]
    choices = get("locked")
    registration = get("formal-plan")
    check(
        get("calibration")["design"] == signature("design")
        and get("screen")["bank"] == signature("calibration")
        and choices["identity"] == get("screen")
        and registration["locked"] == signature("locked")
        and d["plan"] == signature("formal-plan")
        and registration["matched"] == signature("matched/complete"),
        "實驗順序",
    )
    rootcode = root / "01-YOLO/code/07-stepwise"
    for name, h in {
        **get("design")["code"],
        "screen.py": get("screen")["screen"],
        "plan.py": registration["plan"],
        "matched.py": get("matched/plan")["program"],
        "storage8.py": get("activation/complete")["identity"]["implementation"],
    }.items():
        check(digest((rootcode / name).read_bytes()) == h, name)
    groups = spec["groups"]
    base = "w8_w8_w8_w8"
    check(
        spec["initial"] == base
        and len(groups["2"]) == 6
        and sum(map(len, groups.values())) == 47,
        "候選數",
    )
    check(spec["original_weight"] == 0.65 and spec["worst_weight"] == 0.35, "損失權重")
    check(
        spec["tracks"]
        == {"free": None, "balanced": [7, 4, 7, 7], "compact": [6, 4, 6, 6]},
        "路線",
    )
    sizes = get("sizes")
    starts = {}
    keys = set()
    seen = 0
    refs = {v: get(v + "/" + base) for v in ("dev", "mirror")}
    cols = spec["columns"]
    bank = get("calibration")["models"] | get("matched/index")["models"]

    def replay(r, i, start):
        key = r["key"]
        parts = start.split("_")
        parts[i] = r["method"]
        check("_".join(parts) == key, "換區 " + key)
        vals = []
        for v in ("dev", "mirror"):
            p = v + "/" + key
            if p + ".json" not in raw:
                p = "matched/" + p
            event = get(p)
            check(
                signature(p) == r["raw"][v]
                and event["data"] == refs[v]["data"]
                and event["identity"] == get("screen")
                and event["experiment"] == key
                and event["view"] == v
                and sizes[key]["payload"] == event["one_class"]["sha256"]
                and sizes[key]["raw"] == event["one_class"]["model_bytes"],
                p,
            )
            for m in parts:
                if m != "w8":
                    check(event["bank_hashes"]["v" + m] == bank[m]["digest"], p)
            actual = event["metrics"]
            ref = refs[v]["metrics"]
            delta = [ref[k] - actual[k] for k in cols if i != 3 or k != "person_AP"]
            if i == 2:
                score = ref["person_AP"] - actual["person_AP"]
            else:
                score = sum(max(0, x) for x in delta) / len(delta) + 0.35 * max(
                    0, *delta
                )
            check(close(score, r[v]), (p, score, r[v]))
            vals.append(score)
        check(close(0.65 * vals[0] + 0.35 * vals[1], r["score"]), key)
        keys.add(key)

    for track, widths in spec["tracks"].items():
        cur = base
        for i in range(4):
            name = f"decisions/{track}-{i + 1}"
            event = get(name)
            starts[track, i] = cur
            check(
                event["start"] == cur
                and event["control"]["key"] == cur
                and cur.split("_")[i:] == ["w8"] * (4 - i)
                and choices["finals"][track]["stages"][i] == signature(name),
                name,
            )
            methods = (
                groups[str(widths[i])]
                if widths
                else functools.reduce(operator.iadd, groups.values(), [])
            )
            ranked = event["ranking"]
            check(sorted(r["method"] for r in ranked) == sorted(methods), name)
            check(all(r["method"] in groups[str(r["bits"])] for r in ranked), name)
            for r in [event["control"], *ranked]:
                replay(r, i, cur)
                check(sizes[r["key"]]["raw"] == r["model_bytes"], name)
            seen += len(ranked)
            check(
                ranked
                == sorted(
                    ranked, key=lambda r: (r["score"], r["model_bytes"], r["method"])
                ),
                name,
            )
            cur = ranked[0]["key"]
            public = next(
                s for s in d["steps"] if s["track"] == track and s["stage"] == i + 1
            )
            check(
                cur == event["winner"] == public["winner"]
                and len(public["rows"]) == len(ranked) + 1,
                name,
            )
            for p, r in zip(public["rows"], [event["control"], *ranked], strict=True):
                check(
                    p["key"] == r["key"]
                    and p["score"] == r["score"]
                    and p["bytes"] == sizes[r["key"]]["bytes"],
                    name,
                )
        check(cur == choices["finals"][track]["selected"], track)
    check(len(keys) == d["primary"] and seen == 266, "開發筆數")
    check(len(d["bands"]) == 20, "T 比重區間")
    for band in d["bands"]:
        choices_at_step = d["steps"][band["stage"] - 1]["rows"]
        group = [r for r in choices_at_step if r["bits"] == band["bits"]]
        t = next(r for r in group if r["method"] == "t" + str(band["bits"]))
        bounds = band["range"]
        for alpha in [j / 100 for j in range(101)] + bounds:
            losses = {
                r["method"]: alpha * r["dev_loss"] + (1 - alpha) * r["mirror_loss"]
                for r in group
            }
            gap = losses[t["method"]] - min(losses.values())
            inside = bool(bounds) and bounds[0] - 1e-10 <= alpha <= bounds[1] + 1e-10
            check(gap < 1e-9 if inside else gap > 0, ("T 比重", band, alpha))
    cells = set()
    for r in get("matched/complete")["rows"]:
        i = r["stage"] - 1
        start = (
            starts["free", i]
            if r["context"] == "step"
            else choices["finals"]["free"]["selected"]
        )
        check(start == r["start"] and r["bits"] == 2, "兩位元條件")
        replay(r, i, start)
        cells.add((r["context"], i, r["method"]))
    check(
        cells
        == {
            (a, b, c)
            for a in ("step", "final")
            for b in range(4)
            for c in ("aware", "quad", "trif", "t2")
        }
        and keys == set(sizes)
        and len(keys) == d["primary"] + d["extra"],
        "兩位元比較",
    )
    check(
        len(d["subset"]) == 12
        and all(
            r["common"] == 0 for f in ("pixels", "bbat_groups") for r in d["splits"][f]
        ),
        "分割",
    )
    check(
        set(d["results"])
        == set(registration["anchors"] + list(registration["models"])),
        "正式比較",
    )
    check((d["seed"], d["draws"]) == (1213, 10000), "重抽樣")
    verify_trade(rootcode, d, get, signature, raw)
    audit_prior(d, get)
    draws = {}
    anchor = get("pose/w8")
    for tag, r in d["results"].items():
        det = get("detection/" + tag)
        check(
            det["qms"] == r["qms"]
            and det["bytes"] == r["bytes"]
            and det["batch"] == 1
            and det["threshold"] == 0.25
            and det["with_fp_opcode"] == 0
            and det["images"] == 5000
            and det["boxes_sha256"] == r["box_hash"],
            tag,
        )
        if not r["archived"]:
            proof = get("formal/" + tag)
            check(
                get("formal")["completed"][tag] == signature("formal/" + tag)
                and proof["detections"] == signature("detection/" + tag)
                and proof["sports"] == signature("baseball/" + tag)
                and proof["key"] == registration["models"][tag] == r["key"]
                and get("baseball/" + tag)["qms"] == r["qms"]
                and get("sensitivity/formal/" + tag)["n"] == 670,
                tag,
            )
            if r["key"] in sizes:
                check(sizes[r["key"]]["qms"] == r["qms"], tag)
        if r["pose_source"]:
            parent = r["pose_source"]
            p = get("pose/" + parent)
            check(
                get("detection/" + parent)["boxes_sha256"] == r["box_hash"]
                and p["scores"]["AP"] == r["pose_AP"]
                and p["with_fp_opcode"] == 0
                and p["batch"] == 1
                and p["joint_group"] == 4
                and p["m04"] == "w6467"
                and p["qms"] == anchor["qms"]
                and p["scores"]["images"] == 5000
                and p["scores"]["box_threshold"] == 0.25,
                tag,
            )
        else:
            check(r["pose_AP"] == 0 and det["boxes"] == 0, tag)
        draws[tag] = struct.unpack("<10001d", raw["draws/" + tag + ".f64"])
        check(close(draws[tag][0], r["pose_AP"]), tag)

    def verify_interval(diff, c, n, label):
        check(close(diff[0], c["delta"]), label)
        sorted_delta = sorted(diff[1:])
        for p, k in (
            (0.025, "low"),
            (0.975, "high"),
            (0.025 / n, "adjusted_low"),
            (1 - 0.025 / n, "adjusted_high"),
        ):
            check(close(percentile(sorted_delta, p), c[k]), (label, k))

    counts = Counter(c["family"] for c in d["comparisons"])
    for c in d["comparisons"]:
        a, b = c["tag"], c["reference"]
        diff = [x - y for x, y in zip(draws[a], draws[b], strict=True)]
        n = counts[c["family"]]
        check(n == c["n"], c["name"])
        verify_interval(diff, c, n, c["name"])
    parent = choices["finals"]["free"]["selected"].split("_")
    for i, effect in zip(range(4), d["interactions"], strict=True):
        tags = effect["tags"]
        check(effect["region"] == i + 1, i)
        for tag, method in zip(tags, ("aware", "trif", "quad", "t2"), strict=True):
            key = parent.copy()
            key[i] = method
            check(
                registration["models"][tag] == "_".join(key)
                and tag not in registration["activation"],
                tag,
            )
        diff = [
            (t - q) - (b - a)
            for a, b, q, t in zip(*(draws[tag] for tag in tags), strict=True)
        ]
        verify_interval(diff, effect, 4, f"兩位元交互作用 {i + 1}")
        for k in [*cols, "pose_AP"]:
            a, b, q, t = (d["results"][tag][k] for tag in tags)
            check(close((t - q) - (b - a), effect["effects"][k]), k)
    for name, total in (
        ("candidates", 278),
        ("steps", 12),
        ("weights", 192),
        ("two-bit", 32),
        ("activations", 6),
        ("budget", len(d["budget"]["rows"])),
    ):
        with (folder / (name + ".csv")).open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
            check(len(rows) == total, name)
            if name == "candidates":
                for v, r in zip(
                    rows, (r for s in d["steps"] for r in s["rows"]), strict=True
                ):
                    check(
                        close(float(v["綜合損失"]), r["score"])
                        and int(v["部署權重 B"]) == r["bytes"],
                        name,
                    )
    print(
        f"YOLO 逐區實驗通過。已重算 {seen} 次候選評分、32 組兩位元比較、{len(d['comparisons'])} 個配對區間與 4 組交互作用。"
    )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[3])
