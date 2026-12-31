"""Publish numeric activation comparisons, experiment records and calibration choices."""

import act_plan as p
import act_records as a
import assemble_results as s
import channel_groups
import compact_steps
import detection_ci
import local_groups as g
import range_control
import screen_groups
import screen_paths
import screen_pose
import variants as v


def calibration():
    info = p.read(v.DECISION)
    scales = p.read(v.CAL / "scales.json")
    ranking = p.read(v.CAL / "ranking.json")
    shared = p.read(v.CAL / "shared.json")
    assert (
        info["version"]
        == scales["version"]
        == ranking["version"]
        == p.sha(screen_pose.DESIGN)
    )
    assert shared["decision"] == p.sha(v.DECISION) and shared[
        "implementation"
    ] == p.sha(p.CODE / "calibrate.py")
    assert info["scales"] == p.sha(v.CAL / "scales.json") and info["ranked"] == p.sha(
        v.CAL / "ranking.json"
    )
    assert len(ranking["ranks"]) == 157 and info["chosen"] == len(info["sites"])
    details = []
    for step in scales["steps"]:
        for tag in ("base", "extended"):
            row = step[tag]
            details.append(
                dict(
                    mode=tag,
                    bits=step["bits"],
                    loss=row["loss"],
                    shift_px=row["pixels"],
                    cell_change_pct=row["cell_change_pct"],
                    clipped=row["clipped"],
                    **{
                        f"downsample_{i}": q
                        for i, q in enumerate(row["downsample_clips"])
                    },
                )
            )
    p.table(s.T / "scale_check.csv", details)
    records = []
    index = {v.sid(r): i for i, r in enumerate(v.inventory())}
    for rank, item in enumerate(ranking["ranks"], 1):
        k = item["site"]
        r = {
            "rank": rank,
            "site": k,
            "relative_gain_pct": 100 * item["gain"],
            "share_pct": 100 * item["share"],
            "selected": int(k in info["sites"]),
        }
        for record in item["runs"]:
            b = record["bits"]
            assert record == p.read(screen_pose.path(b, index[k]))
            r.update(
                {
                    f"gain_{b}_pct": 100 * record["gain"],
                    f"loss_{b}": record["loss"],
                    f"shift_{b}_px": record["pixels"],
                    f"cell_change_{b}_pct": record["cell_change_pct"],
                }
            )
        records.append(r)
    p.table(s.T / "sensitivity.csv", records)
    p.table(
        s.T / "protection_check.csv",
        [
            dict(
                n=z["n"],
                share_pct=z["share"] * 100,
                gain_pct=100 * z["gain"],
                se_pct=100 * z["se"],
                selected=int(info["chosen"] == z["n"]),
                **row,
            )
            for z in info["checks"]
            for row in z["results"]
        ],
    )
    group = p.read(g.CHOICE)
    assert group["design"] == p.sha(screen_groups.DESIGN)
    assert group["config"] == g.specifications()[group["selected"]]
    cost = group["cost"]
    assert cost == g.costs(group["config"])
    comparison = []
    for k, h in group["sources"].items():
        f = screen_groups.path(k)
        assert p.sha(f) == h
        r = p.read(f)
        assert r["design"] == group["design"]
        c = r["config"]
        comparison.append(
            dict(
                name=k,
                gain_pct=100 * r["gain"],
                se_pct=100 * r["se"],
                selected=int(group["selected"] == k),
                group=c["group"],
                step32_sites=len(c["extra"]),
                **r["budget"],
                **{f"loss_A{z['bits']}": z["loss"] for z in r["scores"]},
            )
        )
    p.table(s.T / "group_search.csv", comparison)
    p.table(
        s.T / "group_check.csv",
        [
            dict(name=k, gain_pct=r["gain"] * 100, se_pct=r["se"] * 100, **q)
            for k, r in group["checks"].items()
            for q in r["scores"]
        ],
    )
    paths = p.read(screen_paths.CHOICE)
    assert paths["design"] == p.sha(screen_paths.DESIGN)
    path_search = []
    for name, h in paths["sources"].items():
        f = screen_paths.path(name)
        assert h == p.sha(f)
        item = p.read(f)
        cfg = item["config"]
        assert cfg == screen_paths.spec()[name] and item["design"] == paths["design"]
        path_search.append(
            dict(
                name=name,
                n=len(cfg["sites"]),
                share_pct=100 * cfg["share"],
                eligible=int(cfg["eligible"]),
                gain_pct=100 * item["gain"],
                se_pct=100 * item["se"],
                proposed=int(name == paths["proposed"]),
                **{f"loss_A{z['bits']}": z["loss"] for z in item["scores"]},
            )
        )
    p.table(s.T / "path_search.csv", path_search)
    p.table(
        s.T / "path_check.csv",
        [dict(name=k, **val) for k, z in paths["holdout"].items() for val in z],
    )
    batches = [
        p.read(f)["samples"]
        for f in (screen_pose.DESIGN, screen_groups.DESIGN, screen_paths.DESIGN)
    ]
    seen = set()
    for case in batches:
        f = screen_pose.ROOT / f"fit_{case['seed']}_2048_plain.json"
        assert p.sha(f) == case["manifest"]
        keys = p.read(f)["image_ids"]
        for stage in ("fit", "check"):
            values = [keys[i] for i in case[stage]]
            assert len(values) == len(set(values)) and seen.isdisjoint(values)
            seen.update(values)
    assert (
        len(seen)
        == 2 * (screen_pose.FIT + screen_pose.CHECK)
        + screen_paths.FIT
        + screen_paths.HOLD
    )
    assert seen.isdisjoint(a.subsets()[0])
    config = {
        "protected_A8": info,
        "shared_consumer": shared,
        "extended_steps": v.PRE_NORM,
        "grouped": group,
        "paths": paths,
        "training": [
            {
                "seed": r["seed"],
                "source": r["dataset"],
                "manifest": r["manifest"],
                "cache": r["cache"],
                "fit": len(r["fit"]),
                "check": len(r["check"]),
            }
            for r in batches
        ],
        "validation_overlap": 0,
        "calibration_overlap": 0,
    }
    p.write(s.AUDIT / "selection.json", config, mutable=True)
    return config


def matrix(scope):
    items = s.effects(scope)
    return [
        {
            "YOLO": f"A{y}",
            **{
                f"MambaPose A{r['pose_bits']}": r["AP"]
                for r in items
                if r["yolo_bits"] == y
            },
        }
        for y in p.BITS
    ]


def profile(scope):
    # Same width unless a marked A8 protection changes the producer.
    rowlist = []
    for tag, net in (("s16", "YOLO"), ("m04", "MambaPose")):
        name = s.pair(scope, 6, 6)[0 if tag == "s16" else 1]
        if tag == "s16":
            rows = p.read(a.target(name))["sites"]
        else:
            rows = p.read(a.dest("input8", name))["sites"]
        for row in v.unique_sites(rows):
            rowlist.append(
                {
                    "network": net,
                    "region": row["region"],
                    "kind": row["kind"],
                    "site": row["site"],
                    "group": row["group"],
                    "code": "A8" if row["bits"] == 8 else "A(b)",
                    "step_bits": row["step_bits"],
                    "step_units": "1 or 32"
                    if scope == "compact" and tag == "m04" and row["step_bits"] == 16
                    else "1",
                }
            )
    return rowlist


def group_costs():
    rows = []
    for cap in (16, *channel_groups.CAPS):
        for b in p.BITS:
            y = "uniform" + str(b)
            main = (y, "grouped" + str(b))
            m = main[1] if cap == 16 else f"g{cap}a{b}"
            key = (y, m)
            same_a8 = ("uniform8", m[:-1] + "8")
            output = p.read(a.dest(*key))
            r = a.points(key)
            assert output["design"]["boxes"] == p.read(a.dest(*main))["design"]["boxes"]
            q = a.totals(output["sites"])
            assert q["code_bpv"] == b
            rows.append(
                dict(
                    max_group=cap,
                    bits=b,
                    detector=y,
                    pose=m,
                    **{k: r[k] for k in a.AP},
                    **a.diff(key, main, prefix="vs_g16_"),
                    **a.diff(key, same_a8, prefix="same_group_A8_"),
                    **a.diff(key, ("uniform8", "compact8"), prefix="primary_A8_"),
                    **a.diff(key, prefix="original_"),
                    arms=r["arms"],
                    boxes=r["boxes"],
                    **q,
                    scan_clips=sum(x[0] for x in output["scans"]),
                )
            )
    p.table(s.T / "group_costs.csv", rows)


def range_check():
    cases = []
    for y, m in range_control.pairs():
        b = int(m[-1])
        key, base, two = (y, m), (y, "grouped" + m[-1]), (y, "compact" + m[-1])
        before, test, packed = [p.read(a.dest(*z)) for z in (base, key, two)]
        assert (
            before["design"]["boxes"]
            == test["design"]["boxes"]
            == packed["design"]["boxes"]
        )
        range_control.check(test["sites"], b)
        actual = compact_steps.check(packed["sites"], b)
        measured, baseline, compact = map(a.points, (key, base, two))
        if b >= 7:
            assert (
                test["raw"] == before["raw"] == packed["raw"]
                and measured == baseline == compact
            )
        qmax, limit = range_control.limit(b)
        ref, result, saved = [
            a.totals(item["sites"]) for item in (before, test, packed)
        ]
        for k in ("values", "features", "matrix_sites", "sites", "reused", "code_bpv"):
            assert ref[k] == result[k] == saved[k]
        assert ref["ideal_bpv"] == saved["ideal_bpv"] and result["code_bpv"] == b
        extended = sum(r["extended_groups"] for r in actual.values())
        count16 = sum(
            r["values"] // r["group"] for r in actual.values() if r["step_bits"] == 16
        )
        cases.append(
            dict(
                bits=b,
                detector=y,
                pose=two[1],
                literal_AP=baseline["AP"],
                range_AP=measured["AP"],
                compact_AP=compact["AP"],
                **a.diff(two, base, prefix="vs_g16_"),
                **a.diff(two, key, prefix="vs_range_"),
                **a.diff(key, base, prefix="range_vs_literal_"),
                literal_clipped=ref["clipped"],
                range_clipped=result["clipped"],
                compact_clipped=saved["clipped"],
                literal_bpv=ref["ideal_bpv"],
                range_bpv=result["ideal_bpv"],
                compact_bpv=saved["ideal_bpv"],
                literal_limit=qmax * 32767,
                matched_limit=qmax * limit,
                compact_limit=qmax * (limit if b == 8 else (limit // 32) * 32),
                extended_groups=extended,
                ordinary_groups=count16,
                extended_pct=100 * extended / count16,
                boxes=measured["boxes"],
                range_AP50=measured["AP50"],
                range_AP75=measured["AP75"],
                range_arms=measured["arms"],
                scan_clips=sum(q[0] for q in test["scans"]),
            )
        )
    p.table(s.T / "range_check.csv", cases)


def publish():
    assert __debug__
    scopes = s.enabled()
    selected = calibration()
    rows = s.collect(scopes)
    group_costs()
    range_check()
    headers = s.primary()
    p.table(s.T / "pose_matrix.csv", matrix(headers))
    p.table(s.T / "activation_map.csv", profile(headers))
    p.table(s.T / "detector_intervals.csv", detection_ci.intervals())
    # BBAT group bootstrap uses the YOLO environment. Check its exported data.
    sports = p.rows(s.T / "sports_intervals.csv")
    assert len(sports) == 45
    for rec in sports:
        y = rec["detector"]
        corpus, c, _ = rec["metric"].split("_")
        f = p.WORK / "sports_draws" / y / f"{corpus}_{c}.json"
        entry = p.read(f)
        assert entry["source"]["design"] == p.sha(a.sport(y))
        assert float(rec["AP"]) == entry["point"] and len(entry["values"]) == 2000
        assert entry["source"]["code"] == p.sha(p.CODE / "sports_ci.py")
    records = s.summarize(headers)
    base = a.points(a.ORIGINAL)
    sources = p.sources()
    metadata = {
        "source": sources,
        "measurement": "COCO val2017, no flip",
        "reference": a.ORIGINAL,
        "original_AP": base["AP"],
        "primary": headers,
        "policies": scopes,
        "detector_profiles": 10,
        "pose_runs": len(rows),
        "persons": sum(z["boxes"] for z in rows),
        "selection": p.sha(s.AUDIT / "selection.json"),
        "activation_map": p.sha(s.T / "activation_map.csv"),
        "selected_profiles": {
            "grouped": selected["grouped"]["selected"],
            "protected": selected["protected_A8"]["sites"],
        },
        "scopes": s.TITLES,
        "results": records,
    }
    p.write(p.OUT / "experiment.json", metadata, mutable=True)
    print(headers, len(rows), "distinct full 5k pose runs")
    for r in records:
        print(
            r["bits"],
            *(
                round(r[k], 4)
                for k in (
                    "AP",
                    "AP50",
                    "AP75",
                    "delta",
                    "low_95",
                    "high_95",
                    "original_delta",
                    "arms",
                )
            ),
        )


if __name__ == "__main__":
    publish()
