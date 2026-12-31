"""Freeze the formal comparisons before reading any validation scores."""

from pathlib import Path

from final06.protocol import BASE, read, sha, write

from .design import (
    ALPHA,
    BITS,
    GROUPS,
    OUT,
    TRACKS,
    TRITS,
    VIEWS,
    Z,
    decision,
    rank,
    replace,
)


def checked(track, i, start, identity):
    """Replay one step against the measured images, including the unchanged arm."""
    path = OUT / "decisions" / f"{track}-{i + 1}.json"
    data = read(path)
    if (
        data["track"],
        data["stage"],
        data["start"],
        data["zone"],
        data["identity"],
    ) != (track, i + 1, start, Z[i], identity):
        raise ValueError(("Wrong decision context", path))
    widths = TRACKS[track]
    methods = GROUPS[widths[i]] if widths else tuple(m for m in BITS if m != "w8")
    table = data["ranking"]
    if (
        sorted(r["method"] for r in table) != sorted(methods)
        or data["control"]["method"] != "w8"
    ):
        raise ValueError(("Missing or repeated candidate", path))
    for row in [data["control"], *table]:
        name = row["method"]
        if row["key"] != replace(start, i, name) or row["bits"] != BITS[name]:
            raise ValueError(("Other region changed", path, name))
        for v in VIEWS:
            f = OUT / v / (row["key"] + ".json")
            reference = read(OUT / v / (BASE + ".json"))
            measured = read(f)
            if (
                measured["identity"] != identity
                or measured["view"] != v
                or sha(f) != row["raw"][v]
                or measured["data"] != reference["data"]
                or measured["one_class"]["sha256"] != row["payload"]
                or measured["one_class"]["model_bytes"] != row["model_bytes"]
                or decision(measured["metrics"], i, reference["metrics"]) != row[v]
            ):
                raise ValueError(("Unverified measurement", f))
        if row["score"] != ALPHA * row["dev"] + (1 - ALPHA) * row["mirror"]:
            raise ValueError(("Weighted score mismatch", path))
    if sorted(table, key=rank) != table or table[0]["key"] != data["winner"]:
        raise ValueError(("Wrong selection", path))
    return data, sha(path)


def frozen():
    lock = read(OUT / "locked.json")
    root = Path(__file__).parent
    identity = {
        "design": sha(OUT / "design.json"),
        "bank": sha(OUT / "calibration.json"),
        "screen": sha(root / "screen.py"),
    }
    if lock["identity"] != identity or read(OUT / "screen.json") != identity:
        raise ValueError("Screen or calibration changed")
    steps = {}
    for track in TRACKS:
        start = BASE
        steps[track] = []
        hashes = []
        for i in range(4):
            data, digest = checked(track, i, start, identity)
            steps[track].append(data)
            hashes.append(digest)
            start = data["winner"]
        if lock["finals"][track] != {"selected": start, "stages": hashes}:
            raise ValueError("Final choice changed")
    return steps


def cases(steps, offers=()):
    """Unique model keys with all their intended contrasts. No validation data here."""
    models, comparisons = {}, []
    known = {BASE: "w8"}

    def add(name, key, ref, kind, zone=0):
        if key not in known:
            known[key] = name
            models[name] = key
        comparisons.append(
            {
                "name": name,
                "tag": known[key],
                "reference": known[ref],
                "kind": kind,
                "region": zone,
            }
        )
        return known[key]

    for track, seq in steps.items():
        for i, data in enumerate(seq, 1):
            add(f"seq{track[0]}{i}", data["winner"], data["start"], track, i)
    chosen = steps["free"][-1]["winner"]
    budget = {}
    for item in offers:
        if item["key"]:
            label = item["id"]
            budget[label] = add("seq" + label, item["key"], BASE, "budget")
    for track, seq in steps.items():
        final = seq[-1]["winner"]
        widths = [BITS[v] for v in final.split("_")]
        if min(widths) >= 3:
            key = "_".join(f"t{b}" for b in widths)
            add("seqt" + track[0], key, final, "all_t_" + track)
    for i, data in enumerate(steps["free"]):
        table = data["ranking"]
        tri = next(r["method"] for r in table if r["method"] in TRITS)
        key = replace(chosen, i, tri)
        add(f"seqtr{i + 1}", key, chosen, "ternary", i + 1)
        add(
            f"seqq{i + 1}", replace(chosen, i, "quad"), key, "quad_minus_ternary", i + 1
        )
    methods = chosen.split("_")
    if min(BITS[m] for m in methods) >= 3:
        uniform = "_".join("w" + str(BITS[m]) for m in methods)
        add("sequf", uniform, chosen, "uniform_free")
    for i, m in enumerate(methods):
        if BITS[m] == 2:
            continue
        t = "t" + str(BITS[m])
        other = next(
            r["method"]
            for r in steps["free"][i]["ranking"]
            if r["bits"] == BITS[m] and r["method"] != t
        )
        if m != t and other != m:
            raise ValueError("Wrong same-width challenger")
        alt = other if m == t else t
        add(
            f"seqalt{i + 1}",
            replace(chosen, i, alt),
            chosen,
            "replace_t" if m == t else "insert_t",
            i + 1,
        )
    modes = {"seqar": "routes", "seqaf": "full", "seqas": "signs"}
    activation_parent = budget.get("risk10", known[chosen])
    for tag, mode in modes.items():
        models[tag] = models[activation_parent]
        comparisons.append(
            {
                "name": tag,
                "tag": tag,
                "reference": activation_parent,
                "kind": "activation_" + mode,
                "region": 0,
            }
        )
    for i in range(4):
        aware, quad, ternary, table = (
            replace(chosen, i, m) for m in ("aware", "quad", "trif", "t2")
        )
        add(f"seqaw{i + 1}", aware, chosen, "input_ternary", i + 1)
        add(f"seqtf{i + 1}", ternary, aware, "ternary_feedback", i + 1)
        add(f"seqft{i + 1}", table, quad, "table_feedback", i + 1)
        add(f"seqx{i + 1}", table, ternary, "feedback_alphabet", i + 1)
        add(f"seqxg{i + 1}", quad, aware, "group_alphabet", i + 1)
    return {
        "models": models,
        "comparisons": comparisons,
        "activation": modes,
        "activation_parent": activation_parent,
        "budget": budget,
    }


def register():
    from . import trade

    trial = OUT / "budget"
    rules = read(trial / "design.json")
    grid = read(trial / "grid.json")
    done = read(trial / "complete.json")
    if (
        rules["locked"] != sha(OUT / "locked.json")
        or rules["rules"] != sha(Path(trade.__file__))
        or rules["packing"] != sha(Path(__file__).with_name("capacity.py"))
        or rules["engine"] != sha(Path(__file__).with_name("budget.py"))
        or done["grid"] != sha(trial / "grid.json")
        or grid["offers"] != trade.select(grid["rows"], grid["w8"])
        or set(done["chosen"]) != {p["key"] for p in grid["offers"] if p["key"]}
    ):
        raise ValueError("Unverified deployment budget")
    result = cases(frozen(), grid["offers"])
    extra = OUT / "matched/complete.json"
    record = read(extra)
    if (
        len(record["rows"]) != 32
        or record["index"] != sha(OUT / "matched/index.json")
        or record["protocol"] != sha(OUT / "matched/plan.json")
        or read(OUT / "matched/plan.json")["parent"] != sha(OUT / "locked.json")
    ):
        raise ValueError("Unverified supplemental analysis")
    result.update(
        matched=sha(extra),
        trade=sha(trial / "complete.json"),
        locked=sha(OUT / "locked.json"),
        plan=sha(Path(__file__)),
        selection="development only",
        anchors=["w8", "balanced", "compact", "r27b", "r27c"],
    )
    write(OUT / "formal-plan.json", result)
    return result


if __name__ == "__main__":
    print(register())
