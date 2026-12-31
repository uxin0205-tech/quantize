"""Release gate for the cross-product, reports, QMS payloads and original-frame tests."""

from collections import Counter
from itertools import product
from math import isclose
from statistics import mean

import design as d
from checkpoint import CHECK, EXTRA, OUTPUT, design
from design import DEST, WORK, read, sha, write
from publication import Y_LABEL, View
from sports_subset import INSTANCE_SHA


def consistent(v):
    expected = set(product(d.DETECTORS, d.RUNS))
    assert set(v.pairs) == expected
    checks = {
        "training": 54,
        "epochs": 486,
        "pilots": 54,
        "weight_changes": 99,
        "thresholds": 3850,
        "joints": 8085,
        "detectors": 7,
        "models": 55,
        "sports_pairs": 770,
        "receipts": 385,
        "image_receipts": 385,
    }
    for name, n in checks.items():
        data = d.rows(DEST / "audit" / (name + ".csv"))
        assert len(data) == n, (name, len(data), n)
        if n >= 385 and name != "epochs":
            assert set(Counter((r["detector"], r["pose"]) for r in data)) == expected
    assert v.ref["AP"] == d.proof()["results"]["n7"]["AP"]
    assert v.ref["boxes"] == 11008 and v.ref["AP75_matched"] == 5146
    assert (
        len(d.rows(DEST / "pose.csv")) == 19 and len(d.rows(DEST / "detector.csv")) == 3
    )
    for r in v.info:
        members = [
            a for a in v.raw if a["group"] == r["group"] and a["yolo"] == r["yolo"]
        ]
        assert (
            len(members)
            == r["n"]
            == (1 if r["group"] == "ptq" else 3) * (1 if r["yolo"] == "PTQ" else 3)
        )
        for k in (
            "AP",
            "AP50",
            "AP75",
            "wrists",
            "elbows",
            "ball_AP",
            "bat_AP",
            "person_AP",
            "coco_ball_AP",
            "coco_bat_AP",
            "interaction",
            "delta",
            "pose_effect",
            "yolo_effect",
            "pair_qms_bytes",
        ):
            assert isclose(
                r[k], mean(m[k] for m in members), rel_tol=0, abs_tol=1e-7
            ), (r["group"], k)
        assert r["wins"] == sum(m["AP"] > v.ref["AP"] for m in members)
        assert r["delta_low"] <= r["delta_high"]
        if r["group"] == "ptq":
            assert (
                r["cell_change_pct"] == r["xy_change_pct"] == r["crop_shift_mean"] == 0
            )
        if r["yolo"] == "PTQ" and r["group"] != "ptq":
            assert (
                r["family_low"] <= r["delta_low"]
                and r["family_high"] >= r["delta_high"]
            )
    assert {r["yolo"] for r in v.info} == set(Y_LABEL)
    arms = d.rows(DEST / "arms.csv")
    assert len(arms) == len(v.info) == 57
    fixed = {r["yolo"]: r["arms"] for r in v.info if r["group"] == "ptq"}
    for r, m in zip(arms, v.info, strict=True):
        assert (r["group"], r["yolo"]) == (m["group"], m["yolo"])
        assert isclose(float(r["delta_arms"]), m["arms"] - fixed["PTQ"], abs_tol=1e-7)
        assert isclose(
            float(r["pose_arms"]), m["arms"] - fixed[m["yolo"]], abs_tol=1e-7
        )
        assert (
            float(r["arms_family_low"])
            <= float(r["arms_low"])
            <= float(r["arms_high"])
            <= float(r["arms_family_high"])
        )
        assert int(r["arm_wins"]) == sum(
            a["arms"] > v.ref["arms"]
            for a in v.raw
            if (a["group"], a["yolo"]) == (m["group"], m["yolo"])
        )
    assert all(0 <= r["xy_change_pct"] <= 100 for r in v.raw)
    for y in v.yolo:
        same = [r for r in v.info if r["yolo"] == y["yolo"]]
        for k in ("person_AP", "ball_AP", "bat_AP", "coco_ball_AP", "coco_bat_AP"):
            assert all(isclose(r[k], y[k], abs_tol=1e-8) for r in same)


def package(v):
    root = DEST / "models"
    official = read(WORK / "bundled.json")
    assert official["manifest"] == sha(root / "runtime/SHA256SUMS")
    assert official["index"] == sha(root / "index.csv")
    checks = read(WORK / "package_checks.json")
    assert checks["manifest"] == official["manifest"] and checks["tag"] == "m04"
    assert set(checks["profiles"]) == set(d.RUNS)
    assert set(checks["coco_samples"]) == set(d.DETECTORS)
    assert all(len(set(val)) == 3 for val in checks["coco_samples"].values())
    idx = {r["profile"]: r for r in d.rows(root / "index.csv")}
    assert set(idx) == set(d.RUNS)
    for r in v.models:
        n = r["pose"]
        m = idx[n]
        f = root / m["weights"]
        assert sha(f) == m["sha256"] == r["pose_qms_sha256"]
        assert (
            r["pose_payload"]
            == m["payload_sha256"]
            == d.model_record(n)["payload_sha256"]
        )
        assert f.stat().st_size == r["pose_qms_bytes"]
        assert all("float" not in v for v in checks["profiles"][n]["types"])
    for det in v.box:
        assert det["detector_sha256"] == sha(
            d.YOLO / "models/runtime/models" / (det["detector"] + ".qms")
        )
    probe = checks["machine"]
    assert probe["summary"]["kernels"] == len(probe["binaries"]) > 0
    frames = []
    for path in sorted((WORK / "single_check").glob("*.json")):
        run = read(path)
        vrow = v.pairs[run["detector"], run["pose"]]
        assert run["coco_checked"] and run["detector_sha256"] == vrow["detector_sha256"]
        if run["people"]:
            assert run["pose_sha256"] == vrow["pose_qms_sha256"]
        frames.append(
            {
                **{
                    k: run[k]
                    for k in ("detector", "pose", "coco_checked", "image_sha256")
                },
                **{k: len(run[k]) for k in ("people", "ball", "bat")},
                "result_sha256": sha(path),
            }
        )
    cases = {(r["detector"], r["pose"], r["coco_checked"]): r for r in frames}
    best = max(v.raw, key=lambda r: r["AP"])
    a = cases["c6ptq", "ptq", 43816]
    b = cases[best["detector"], best["pose"], 43816]
    assert a["image_sha256"] == b["image_sha256"]
    assert all((r["people"], r["ball"], r["bat"]) == (2, 1, 1) for r in (a, b))
    assert cases["c6d20s1221", "tj1222", 231747]["people"]
    assert not cases["c6ptq", "ptq", 285]["people"]
    return {
        **official,
        "sample_indices": checks["coco_samples"],
        "verified_crops": 55 * 7 * 3,
        "machine_summary": probe["summary"],
        "machine_scope": probe["scope"],
        "fixture_report_sha256": sha(WORK / "package_checks.json"),
        "frame_checks": frames,
    }


def supplement():
    compare = read(OUTPUT / "summary.json")
    assert compare["design"] == design() and compare["verified_replay"]
    data = d.rows(OUTPUT / "results.csv")
    checks = read(CHECK / "package_checks.json")
    keys = {r["profile"]: r for r in d.rows(OUTPUT / "models/index.csv")}
    assert (
        set(keys) == set(EXTRA) == set(checks["profiles"]) == {r["pose"] for r in data}
    )
    assert len(data) == 3 and checks["manifest"] == sha(
        OUTPUT / "models/runtime/SHA256SUMS"
    )
    assert set(checks["coco_samples"]) == {"c6ptq"}
    for row in data:
        key = row["pose"]
        assert keys[key]["sha256"] == sha(OUTPUT / "models" / keys[key]["weights"])
        receipt = read(CHECK / "c6ptq/results" / (key + ".json"))
        assert float(row["AP"]) == receipt["result"]["AP"]
        assert (
            receipt["audit"]["model"]["payload_sha256"] == keys[key]["payload_sha256"]
        )
        assert (
            read(CHECK / "fits" / (key + ".json"))["history"]
            == read(WORK / "fits" / (row["source"] + ".json"))["history"][
                : int(row["epoch"]) + 1
            ]
        )
    assert isclose(mean(float(row["AP"]) for row in data), compare["AP"], abs_tol=1e-9)
    return {
        "models": len(data),
        "pairs": 3,
        "detector": "c6ptq",
        "manifest": checks["manifest"],
        "checked_crops": len(checks["coco_samples"]["c6ptq"]) * len(data),
        "fixture_report_sha256": sha(CHECK / "package_checks.json"),
    }


def recommendations(v):
    """Give model consumers a reproducible pair and a separate exploratory result."""
    assert v.best == v.ref

    def describe(row):
        detector = "../yolo_qat/models/runtime/models/" + row["detector"] + ".qms"
        pose = "models/runtime/models/" + row["pose"] + ".qms"
        assert sha(DEST / detector) == row["detector_sha256"]
        assert sha(DEST / pose) == row["pose_qms_sha256"]
        group = v.by[row["yolo"], row["group"]]
        return {
            "detector": row["detector"],
            "pose": row["pose"],
            "detector_weights": detector,
            "pose_weights": pose,
            "detector_sha256": row["detector_sha256"],
            "pose_sha256": row["pose_qms_sha256"],
            "qms_bytes": row["pair_qms_bytes"],
            "coco_pose": {
                key: row[key]
                for key in ("AP", "AP50", "AP75", "delta", "delta_low", "delta_high")
            },
            "coco_person_AP": row["person_AP"],
            "bbat_ball_AP": row["ball_AP"],
            "bbat_bat_AP": row["bat_AP"],
            "method_summary": {
                key: group[key]
                for key in ("yolo", "scope", "method", "n", "AP", "delta", "wins")
            },
        }

    return {
        "criterion": "Mean COCO val2017 pose AP over all available seed pairs for each method",
        "paths_relative_to": "recommendation.json directory",
        "command": "code/run_pair.py",
        "original_settings_unchanged": True,
        "recommended": describe(v.pairs["c6ptq", "ptq"]),
        "exploratory_highest_single_pair": describe(v.single),
        "positive_pairs_by_detector": dict(
            Counter(r["detector"] for r in v.raw if r["delta"] > 0)
        ),
    }


def main():
    assert __debug__
    v = View()
    consistent(v)
    verified = package(v)
    assert d.read(d.BASE / "selected.json") == d.CHOICE
    assert (
        sha(d.plan.ROM / "m04-int16.bin")
        == sha(DEST / "models/rom/m04-int16.bin")
        == d.proof()["rom"]
    )
    protocol = read(WORK / "protocol.json")
    assert all(sha(d.CODE / k) == s for k, s in protocol["codes"].items())
    write(DEST / "audit/protocol.json", protocol, mutable=True)
    assert sha(WORK / "protocol.json") == sha(DEST / "audit/protocol.json")
    write(DEST / "recommendation.json", recommendations(v), mutable=True)
    assert sum(1 for k in (DEST / "figures").glob("*.svg")) == 6
    assert sum(1 for k in (DEST / "figures").glob("*.png")) == 6
    assert (DEST / "README.md").is_file()
    for k in ("index.html", "figures.pdf", "ap_table.png", "tables.pdf", "tables.xlsx"):
        assert (DEST / k).stat().st_size > 10000
    files = {
        str(p.relative_to(DEST)): sha(p)
        for p in sorted(DEST.rglob("*"))
        if p.is_file()
        and not {"runtime", "rom", "__pycache__"}.intersection(
            p.relative_to(DEST).parts
        )
        and p.name not in ("provenance.json", ".gitignore")
    }
    out = {
        "detectors": len(v.box),
        "poses": len(v.models),
        "unique_pose_payloads": len({r["pose_payload"] for r in v.models}),
        "unchanged_xy_vs_ptq": [
            r["pose"]
            for r in v.raw
            if r["pose"] != "ptq"
            and r["detector"] == "c6ptq"
            and r["xy_change_pct"] == 0
        ],
        "combinations": len(v.raw),
        "means": len(v.info),
        "coco_images": 5000,
        "images_per_pair": 5000,
        "no_flip": True,
        "person_threshold": 0.25,
        "pose_crops": sum(r["boxes"] for r in v.raw),
        "crops_by_detector": {r["detector"]: r["boxes"] for r in v.box},
        "labels_sha256": d.proof()["annotations"],
        "instances_sha256": INSTANCE_SHA,
        "protocol": sha(WORK / "protocol.json"),
        "base_sha256": sha(d.BASE / "selected.json"),
        "baseline": d.CHOICE["policy"],
        "detector_sources": {
            str(p.relative_to(d.DATA)): sha(p)
            for p in [
                d.YOLO / "results.csv",
                d.YOLO / "coco_results.csv",
                d.YOLO / "models/index.csv",
                d.YOLO / "audit/rates.csv",
            ]
        },
        "original_settings_unchanged": True,
        "qms": verified,
        "supplement": supplement(),
        "files": files,
    }
    write(DEST / "provenance.json", out, mutable=True)
    print("Verified", len(files), "files and", out["pose_crops"], "person crops")


if __name__ == "__main__":
    main()
