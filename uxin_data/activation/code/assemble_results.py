"""Assemble the measured APs and audit trails. Does not require a GPU."""

from itertools import product

import act_plan as p
import act_records as a
import channel_groups
import compact_steps
import local_groups as g
import numpy as np
import range_control
import sweep_extra
import sweep_groups
import sweep_pose
import variants as v

T = p.OUT / "tables"
AUDIT = p.OUT / "audit"
TITLES = {
    "input": "Matrix inputs",
    "uniform": "Original scales",
    "scaled": "Extended scales",
    "protected": "Selected A8",
    "grouped": "Local groups",
    "compact": "Two-unit steps",
}


def enabled():
    scopes = ["input", "uniform", "scaled"]
    if p.read(v.DECISION)["chosen"]:
        scopes.append("protected")
    if p.read(g.CHOICE)["selected"] != "scaled":
        scopes.extend(("grouped", "compact"))
    return scopes


def primary():
    return "compact" if "compact" in enabled() else "scaled"


def pair(scope, yb, mb):
    y = ("input" if scope == "input" else "uniform") + str(yb)
    m = scope + str(mb)
    if scope == "protected" and mb == 8:
        m = "scaled8" if p.read(v.DECISION)["widen"] else "uniform8"
    return y, m


def experiments(scopes):
    keys = []
    for scope in scopes:
        if scope in p.SCOPES:
            keys.extend(sweep_pose.pairs(scope))
        elif scope == "grouped":
            keys.extend(sweep_groups.pairs())
        elif scope == "compact":
            keys.extend(compact_steps.pairs("compact-all"))
        else:
            keys.extend(sweep_extra.pairs(scope))
    keys.extend(channel_groups.pairs())
    keys.extend(range_control.pairs())
    assert len(keys) == len(set(keys))
    return keys


def ids(key):
    return {"detector": key[0], "pose": key[1]}


def summarize(scope):
    rows = []
    anchor = pair(scope, 8, 8)
    for b in p.BITS:
        key = pair(scope, b, b)
        only_y = pair(scope, b, 8)
        only_m = pair(scope, 8, b)
        base = a.points(key)
        rhs = a.detector(key[0])
        info = p.read(a.dest(*key))
        entries = v.unique_sites(info["sites"])
        total = sum(r["values"] for r in entries)
        same = sum(r["values"] for r in entries if r["bits"] == b)
        wide = sum(r[0] for r in info["scans"])
        d = dict(
            scope=scope,
            bits=b,
            **ids(key),
            **{k: base[k] for k in a.AP},
            **a.diff(key, anchor),
            **a.diff(key, prefix="original_"),
            yolo_only_AP=a.points(only_y)["AP"],
            pose_only_AP=a.points(only_m)["AP"],
            person_AP=rhs["person_AP"],
            ball_AP=rhs["ball_AP"],
            bat_AP=rhs["bat_AP"],
            bbat_ball_AP=rhs["bbat_ball_AP"],
            bbat_bat_AP=rhs["bbat_bat_AP"],
            mlb_ball_AP=rhs["mlb_ball_AP"],
            bbat_endpoints=rhs["bbat_endpoints"],
            arms=base["arms"],
            wrists=base["wrists"],
            elbows=base["elbows"],
            PCK_all=base["all"],
            images=5000,
            boxes=base["boxes"],
            after_nms=base["after_nms"],
            same_width_pct=100 * same / total,
            scan_clips=wide,
        )
        assert scope == "protected" or d["same_width_pct"] == 100.0
        rows.append(d)
    return rows


def effects(scope):
    rows = []
    base = pair(scope, 8, 8)
    for yb, mb in product(p.BITS, repeat=2):
        k = pair(scope, yb, mb)
        y = pair(scope, yb, 8)
        m = pair(scope, 8, mb)
        scores = [a.pose(*q) for q in (k, y, m, base)]
        d = dict(
            scope=scope,
            yolo_bits=yb,
            pose_bits=mb,
            **ids(k),
            **{key: scores[0][0][key] for key in a.AP},
            **a.diff(k, base),
            **a.diff(y, base, prefix="yolo_"),
            **a.diff(m, base, prefix="pose_"),
            **a.diff(k, y, prefix="fixed_yolo_"),
            **a.diff(k, m, prefix="fixed_pose_"),
        )
        d["interaction"] = d["delta"] - d["yolo_delta"] - d["pose_delta"]
        x, z, q, r = (t[1] for t in scores)
        lo, hi = np.percentile(x - z - q + r, [2.5, 97.5])
        d.update(interaction_low_95=float(lo), interaction_high_95=float(hi))
        for key in ("boxes", "arms", "wrists", "elbows", "AP_M", "AP_L"):
            d[key] = scores[0][0][key]
        rows.append(d)
    return rows


def coverage(scopes):
    from sweep_det import target

    details, regions, overall = [], [], []

    def add(tag, name, source, measure, unit):
        rows = source["sites"]
        width = int(name[-1])
        active = v.unique_sites(rows)
        assert {r["bits"] for r in active} <= {8, width}
        assert len(rows) == len({(r["kind"], r["site"]) for r in rows})
        assert all(r["calls"] > 0 and 0 <= r["clipped"] <= r["values"] for r in rows)
        spec = {
            "network": tag,
            "policy": name,
            "bits": width,
            "evaluation": measure,
            "units": unit,
        }
        allsites = a.totals(rows)
        assert allsites["matrix_sites"] == (152 if tag == "YOLO" else 63)
        assert allsites["features"] == (
            (163 if tag == "YOLO" else 152) if not name.startswith("input") else 0
        )
        scans = source.get("scans", [])
        overall.append(
            dict(
                **spec,
                **allsites,
                scan_clips=sum(q[0] for q in scans),
                scan_updates=sum(q[1] for q in scans),
            )
        )
        for r in p.levels("s16" if tag == "YOLO" else "m04"):
            group = [row for row in rows if row["region"] == r]
            regions.append(dict(**spec, region=r, **a.totals(group)))
        for row in active:
            details.append(
                dict(
                    network=tag,
                    policy=name,
                    evaluation=measure,
                    units=unit,
                    **{"extended_groups": 0, **row},
                    zero_pct=100 * row["to_zero"] / max(row["nonzero"], 1),
                    clipped_pct=100 * row["clipped"] / row["values"],
                )
            )

    for scope in p.SCOPES:
        for d in p.conditions(scope):
            add("YOLO", d, p.read(target(d)), "COCO val2017", 5000)
    saved = set()
    for s in scopes:
        for b in p.BITS:
            m = pair(s, b, b)[1]
            if m in saved:
                continue
            saved.add(m)
            fixed = p.read(a.dest("input8", m))
            assert fixed["n"] == 11008
            add("MambaPose", m, fixed, "input8", 11008)
    p.table(T / "coverage.csv", overall)
    p.table(T / "regions.csv", regions)
    p.table(AUDIT / "sites.csv", details)
    return overall


def comparisons(scopes):
    rows = []
    for s in scopes:
        for b in p.BITS:
            y, m = pair(s, b, b)
            for name in dict.fromkeys(("input8", y)):
                key = (name, m)
                for r in dict.fromkeys(
                    ("input8", "uniform" + str(b), "scaled" + str(b))
                ):
                    other = (name, r)
                    if key == other or not a.record(*other).is_file():
                        continue
                    rows.append(
                        dict(
                            scope=s,
                            bits=b,
                            detector=name,
                            pose=m,
                            reference=r,
                            AP=a.points(key)["AP"],
                            reference_AP=a.points(other)["AP"],
                            **a.diff(key, other),
                        )
                    )
    return rows


def collect(scopes):
    # Check original A8 and all integer predictions before publishing.
    assert p.sources() == p.read(p.WORK / "sources.json")
    keys = experiments(scopes)
    rows = []
    joints = []
    subsets = []
    levels = []
    checks = []
    for k in keys:
        rows.append(a.row(k))
        j, sub, ok = a.joint_info(k)
        joints.extend(j)
        subsets.extend(sub)
        levels.extend(ok)
        checks.append(
            dict(
                **ids(k),
                result=p.sha(a.record(*k)),
                **{
                    name: val
                    for name, val in p.read(a.record(*k)).items()
                    if name not in ("result", "detector", "pose")
                },
            )
        )
    assert all(r["images"] == 5000 for r in rows)
    p.table(T / "all_pairs.csv", rows)
    p.table(T / "sports_frames.csv", subsets)
    p.table(T / "joints.csv", joints)
    p.table(T / "oks.csv", levels)
    p.table(AUDIT / "predictions.csv", checks)
    detectors = [a.detector(y) for s in p.SCOPES for y in p.conditions(s)]
    p.table(T / "detectors.csv", detectors)
    scores = []
    matrix = []
    for s in scopes:
        scores.extend(summarize(s))
        matrix.extend(effects(s))
    p.table(T / "equal_width.csv", scores)
    p.table(T / "factorial.csv", matrix)
    p.table(T / "pose_changes.csv", comparisons(scopes))
    p.table(p.OUT / "results.csv", summarize(primary()))
    coverage(scopes)
    return rows
