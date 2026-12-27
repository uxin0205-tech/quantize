"""Reconstruct region rankings and their actual selection rules from frozen ledgers.

The same key may occur in two YOLO protocols. Never pool their losses. The
secondary analysis is a replay of existing decisions, without selecting new weights.
"""

import math
from statistics import mean

from final06.protocol import ROOT, RUN, read, sha
from region_layout import REGIONS

from .share import SHARE, M, Y, save_table

W8 = "w8_w8_w8_w8"
REF = {"s16": "p6_t4_t6_p6", "m04": "t4_t4_t4_w8"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def loss(w8, v):
    check(len(w8) == 8 and w8.keys() == v.keys(), "Expected the eight YOLO metrics")
    falls = [max(0, w8[k] - v[k]) for k in w8]
    return mean(falls) + 0.35 * max(falls)


def change(key, i, m):
    x = key.split("_")
    x[i] = m
    return "_".join(x)


def development(tag):
    root = ROOT / "runs" / tag / "adaptive"
    raw = read(root / "locked.json")
    other = "mirror" if tag == "s16" else "confirmation"
    data = {}
    for view in ("dev", other):
        rows = {}
        for key, digest in raw["ledgers"][view].items():
            file = root / view / (key + ".json")
            check(digest == sha(file), key)
            r = read(file)
            check(
                r["key"] == key
                and "_".join(r["policy"][z] for z in REGIONS[tag]) == key,
                key,
            )
            rows[key] = r
        ref = rows[W8]
        for key, r in rows.items():
            check(r["data"] == ref["data"], ("non-paired", view, key))
            if tag == "s16":
                check(
                    math.isclose(
                        loss(ref["metrics"], r["metrics"]), r["loss"], abs_tol=1e-9
                    ),
                    ("loss", key),
                )
        data[view] = rows
    main = data["dev"]
    diff = data[other]
    distinct = len({r["payload_sha256"] for r in main.values()})
    check((len(main), distinct) == (raw["development"], raw["unique_payloads"]), tag)
    doc = read(ROOT / "docs" / f"{tag}-adaptive-results.json")
    rule = raw["decision"]
    check(doc["selection"] == rule and set(doc["development"]) == set(main), tag)
    y = tag == "s16"
    if y:
        check((rule["original"], rule["mirror"]) == (0.65, 0.35), tag)
    else:
        check(rule["confirmation"] == diff[W8]["data"], tag)
    ranked = {}
    for tier, group in rule["losses" if y else "scores"].items():
        order = sorted(
            group,
            key=lambda k: (group[k] if y else -group[k], main[k]["model_bytes"], k),
        )
        check(order[0] == raw["chosen"][tier]["key"] == doc["chosen"][tier], tier)
        for rank, k in enumerate(order, 1):
            rec = main[k]
            r = diff[k]
            check(
                all(
                    rec[f] == r[f]
                    for f in ("payload_sha256", "model_bytes", "bank_hashes")
                ),
                k,
            )
            check(k not in ranked and rec["model_bytes"] <= rule["budgets"][tier], k)
            if y:
                val = 0.65 * rec["loss"] + 0.35 * r["loss"]
            else:
                check(rec["saturations"] == r["saturations"] == 0, k)
                val = (rec["metrics"]["AP"] + r["metrics"]["AP"]) * 0.5
            check(val == group[k], k)
            ranked[k] = {
                "tier": tier,
                "limit_bytes": rule["budgets"][tier],
                "rank": rank,
                "decision": val,
            }
    output = {}
    for k, r in main.items():
        snap = doc["development"][k]
        check(
            all(snap[f] == r[f] for f in ("model_bytes", "payload_sha256"))
            and all(snap[f] == v for f, v in r["metrics"].items()),
            k,
        )
        row = {
            "key": k,
            "bits": snap["bits"],
            **r["policy"],
            "model_bytes": r["model_bytes"],
            **r["metrics"],
            **({"loss": r["loss"]} if y else {"saturations": r["saturations"]}),
        }
        if k in diff:
            d = diff[k]
            check(r["payload_sha256"] == d["payload_sha256"], k)
            row.update(
                {"mirror_loss": d["loss"]}
                if y
                else {
                    "confirmation_AP": d["metrics"]["AP"],
                    "confirmation_saturations": d["saturations"],
                }
            )
        if k in ranked:
            row.update(ranked[k])
        row["payload_sha256"] = r["payload_sha256"]
        row["source_sha256"] = raw["ledgers"]["dev"][k]
        row["second_sha256"] = raw["ledgers"][other].get(k)
        output[k] = row
    if y:
        heads = read(root / "heads.json")
        joint = read(root / "joint.json")
        for tier, item in heads.items():
            check(
                len(item["parents"])
                == len({k.rsplit("_", 2)[0] for k in item["parents"]})
                == 5,
                tier,
            )
            check(all(k in output for k in item["parents"] + item["evaluate"]), tier)
            for group in (joint[tier]["estimate"], read(root / "branch_nominees.json")):
                for k, rec in group.items():
                    check(
                        all(main[k][f] == rec[f] for f in ("metrics", "model_bytes")),
                        ("unconfirmed branch", k),
                    )
            print(
                tier,
                "heads",
                len(item["evaluate"]),
                "branch pairs",
                joint[tier]["pairs"],
                "checked",
                len(joint[tier]["estimate"]),
            )
    print(
        tag,
        "keys, payloads, second views, ranked",
        len(output),
        distinct,
        len(diff),
        len(ranked),
    )
    return output


def controls(tag, ledger):
    base = RUN / "followup" / tag
    y = tag == "s16"
    home = RUN / tag
    files = (home if y else base) / "dev"
    study = read(base / "sweep.json")
    screen = read(home / "screen.json")
    check(screen["data"] == study["data"], tag)
    results = study["results"]
    rows = []

    def load(key):
        row = read(files / (key + ".json"))
        check(row["data"] == study["data"], key)
        if key in results:
            check(
                all(row[k] == v for k, v in results[key].items()),
                ("sweep changed", key),
            )
        if y:
            expected = loss(results[W8]["metrics"], row["metrics"])
            check(math.isclose(expected, row["loss"], abs_tol=1e-9), key)
        return row

    cache = {k: load(k) for k in results}
    winners = []

    def emit(stage, key, z, method, r, rank, field, direction):
        metric = r["loss"] if field == "loss" else r["metrics"][field]
        fixed = change(key, REGIONS[tag].index(z), "?")
        rows.append(
            {
                "design": stage,
                "zone": z,
                "fixed": fixed,
                "method": method,
                "key": key,
                "metric": field,
                "prefer": direction,
                "score": metric,
                "rank": rank,
                **r["metrics"],
                "archive_bytes": r["one_class"]["model_bytes"]
                if y
                else r["model_bytes"],
                "payload_sha256": r["one_class"]["sha256"]
                if y
                else r["payload_sha256"],
            }
        )

    for z, group in study["groups"].items():
        i = REGIONS[tag].index(z)
        field = "person_AP" if z == "detect" else "loss" if y else "AP"

        def order(m, group=group, field=field):
            k = group[m]
            r = cache[k]
            return (
                r["loss"] if field == "loss" else -r["metrics"][field],
                r["one_class"]["model_bytes"] if y else r["model_bytes"],
                k,
            )

        names = sorted(group, key=order)
        check(names == study["order"][z], z)
        winners.append(names[0])
        for rank, m in enumerate(names, 1):
            k = group[m]
            check(k == change(REF[tag], i, m), k)
            emit(
                "four_bit",
                k,
                z,
                m,
                cache[k],
                rank,
                field,
                "min" if field == "loss" else "max",
            )
    if not y:
        winners.append("w8")
    check("_".join(winners) == study["mixed"], tag)
    if y:
        for n, k in enumerate(screen["order"], 1):
            record = load(k)
            check(record["loss"] == screen["loss"][k], k)
            emit("neck_grid", k, "neck", k.split("_")[1], record, n, "loss", "min")
    else:
        for b, groups in screen["rankings"].items():
            for z, alts in groups.items():
                i = REGIONS[tag].index(z)
                for n, r in enumerate(alts, 1):
                    k = change(W8, i, r["name"])
                    old = ledger[k]
                    check(
                        (old["AP"], old["model_bytes"], old["payload_sha256"])
                        == (r["dev_AP"], r["bytes"], r["sha256"]),
                        k,
                    )
                    emit(
                        "w8_except_one_" + b,
                        k,
                        z,
                        r["name"],
                        {"metrics": {"AP": old["AP"]}, **old},
                        n,
                        "AP",
                        "max",
                    )
        start = read(home / "study/start.json")
        for b in ("3", "4"):
            for n, k in enumerate(start[b + "bit_order"], 1):
                r = read(home / "study/dev" / (k + ".json"))
                check(
                    r["data"] == study["data"] and r["metrics"]["AP"] == start["AP"][k],
                    k,
                )
                rows.append(
                    {
                        "design": "joint_" + b,
                        "key": k,
                        "metric": "AP",
                        "prefer": "max",
                        "score": r["metrics"]["AP"],
                        "AP": r["metrics"]["AP"],
                        "rank": n,
                        "archive_bytes": r["model_bytes"],
                        "payload_sha256": r["payload_sha256"],
                    }
                )
    print(tag, "controlled", len(rows), "picked", study["mixed"])
    return rows


def main():
    for tag, area in (("s16", Y), ("m04", M)):
        d = development(tag)
        c = controls(tag, d)
        where = SHARE / area / "data"
        save_table(where / "development.csv", list(d.values()))
        save_table(where / "region-tests.csv", c)


if __name__ == "__main__":
    main()
