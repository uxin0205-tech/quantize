"""Collect C6 / H5 / C7 / variable. Keep every measurement and select just one ternary."""

import csv
import json
import sys

from head_plan import (
    AP,
    CASES,
    CONTROL,
    DEST,
    ENGINE,
    FROZEN,
    HERE,
    LAYERS,
    NECK_CODE,
    ORIGIN,
    PERSON_EVIDENCE,
    ROOT,
    TRITS,
    VIEWS,
    WIDTH,
    WORK,
    bank_path,
    check_anchors,
    key,
    read,
    reference,
    result_path,
    sha,
)

sys.path.insert(0, str(ENGINE))
from stepwise.design import ALPHA, COST, decision

AUDIT = DEST / "audit"
ORIGINAL_WEIGHT = ALPHA
ALL_W8 = "w8_w8_w8_w8"
TRIT = "三元權重"


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify_sources():
    anchor = check_anchors()
    sources = read(ENGINE / "runs/final06/system/sources.json")["base"]
    design = read(ORIGIN / "design.json")
    rules = design["design"]
    assert rules["original_weight"] == ORIGINAL_WEIGHT
    assert rules["zones"] == ["backbone", "neck", "detect", "pose"]
    assert rules["ternary"] == list(TRITS)[:-1]
    assert rules["loss"][3] == "mean positive loss + 0.35 max over 7 sport metrics"
    assert rules["worst_weight"] == COST == 0.35 and ALPHA == 0.65
    assert rules["calibration_per_source"] == 128
    assert rules["training_seed"] == 1220 and rules["fitting_steps"] == 24
    assert (
        sha(ENGINE.parent / "system" / sources["inputs"]["s16"]["source"])
        == sources["inputs"]["s16"]["source_sha256"]
    )
    for files, folder in (
        ("code", ENGINE / "stepwise"),
        ("sources", ENGINE),
        ("legacy", ENGINE.parent / "yolo/yolo_quantize/src/yolo_quantize"),
    ):
        for fn, h in design[files].items():
            assert sha(folder / fn) == h
    splits = read(ORIGIN / "splits.json")
    assert not any(r["common"] for k in ("pixels", "bbat_groups") for r in splits[k])
    historical = read(ORIGIN / "decisions/free-4.json")
    assert historical["start"] == "n7_n7_p7_w8" and historical["zone"] == "pose"
    old_ranks = {}
    for b in (4, 6, 7):
        group = [r["method"] for r in historical["ranking"] if r["bits"] == b]
        old_ranks[str(b)] = {
            "rank": group.index("h" + str(b)) + 1,
            "candidates": len(group),
        }
    base = read(ORIGIN / "capacity" / (ALL_W8 + ".json"))
    ref = {v: read(ORIGIN / v / (ALL_W8 + ".json")) for v in VIEWS}
    assert all(
        r["one_class"]["sha256"] == base["payload"]
        and r["data"] == read(reference(v))["data"]
        for v, r in ref.items()
    )
    assert anchor["bank_hashes"]["w8"] == sources["inputs"]["s16"]["w8_sha256"]
    return {
        "model": "S16",
        "system_commit": sources["commit"],
        "source": sources["inputs"]["s16"],
        "design_sha256": sha(ORIGIN / "design.json"),
        "activation": rules["A"],
        "seed": rules["training_seed"],
        "data": ref["dev"]["data"],
        "columns": rules["columns"],
        "splits": {
            k: v for k, v in splits["sets"].items() if not k.startswith("formal_")
        },
        "worst_weight": COST,
        "stage": 4,
        "person_reference_sha256": sha(PERSON_EVIDENCE),
        "control_outputs": {v: anchor[v]["outputs"] for v in VIEWS},
        "h_prior": {
            "backbone": "N7",
            "neck": "N7",
            "person": "C7",
            "rank": old_ranks,
            "sha256": sha(ORIGIN / "decisions/free-4.json"),
        },
        "frozen_hashes": {k: anchor["bank_hashes"][k] for k in FROZEN},
        "control_qms_bytes": anchor["qms_bytes"],
        "control_qms_sha256": anchor["qms_sha256"],
        "reference_qms_bytes": base["bytes"],
        "all_w8": {v: r["metrics"] for v, r in ref.items()},
        "original_weight": ORIGINAL_WEIGHT,
    }


def backbone():
    # Preserve the original precision; C is the p-series here as well.
    old = read_rows(NECK_CODE.parent / "backbone.csv")
    ref = read_rows(DEST.parent / "yolo_backbone/results.csv")
    by_setting = {(r["method"], r["bits"]): r for r in ref}
    past = read(NECK_CODE.parent / "audit/evidence.json")["backbone"]["records"]
    by_id = {r["key"].split("_")[0]: r for r in past}
    assert len(old) == len(by_setting) == len(ref) == 17
    for row in old:
        item = by_setting[row["method"], row["bits"]]
        prior = by_id[item["run"]]
        assert all(
            float(item[c]) == float(row[c]) == prior["dev"]["metrics"][c] for c in AP
        )
        assert (
            prior["qms_bytes"] == int(row["qms_bytes"])
            and row["variant"] == prior["variant"]
        )
        assert sha(ROOT / prior["dev"]["path"]) == prior["dev"]["sha256"]
    return sorted(old, key=lambda r: -int(r["bits"]))


def checked(name, source):
    m, b = CASES[name]
    cap = read(WORK / "capacity" / (name + ".json"))
    assert cap["key"] == key(name)
    hashes = dict(source["frozen_hashes"])
    recipe = {}
    if name != CONTROL:
        bank = bank_path(name)
        info = read(bank / "spec.json")
        assert info["bits"] == b and info["id"] == name and "pose" in info["regions"]
        assert info["base_sha256"] == source["source"]["w8_sha256"]
        assert sha(bank / "ints.npz") == info["sha256"]
        recipe = info["recipe"]
        assert (
            recipe.get("protocol", recipe.get("source")) == source["design_sha256"]
            and recipe["seed"] == source["seed"]
        )
        if name in hashes:
            assert hashes[name] == info["sha256"]
        hashes[name] = info["sha256"]
    else:
        assert cap["qms_sha256"] == source["control_qms_sha256"]
        hashes[name] = source["source"]["w8_sha256"]
    assert cap["bank_hashes"] == hashes
    hist = cap["histogram"]
    assert sum(hist.values()) == WIDTH and cap["head_bytes"] * 8 == b * WIDTH
    if b == 3:
        assert set(hist) == {"-1", "0", "1"}
    measures = {}
    for v in VIEWS:
        path = result_path(name, v)
        r = read(path)
        req = (*FROZEN, name)
        assert r["key"] == key(name) and r["view"] == v and r["model"] == "s16"
        assert r["policy"] == dict(
            zip(("backbone", "neck", "detect", "pose"), req, strict=True)
        )
        assert r["bank_hashes"] == hashes and cap["one_class"] == r["one_class"]
        assert (
            r["payload_sha256"] == cap["one_class"]["source_sha256"]
            and r["one_class"]["removed_parameters"] == 60909
        )
        assert r["data"] == source["data"] and r["images"] == {
            "detect": 384,
            "pose": 856,
        }
        assert r["integer_ops"] > 0 and set(r["types"]) <= {
            "torch.bool",
            "torch.int8",
            "torch.uint8",
            "torch.int16",
            "torch.int32",
            "torch.int64",
        }
        assert r["ball"]["gt"] == 362 and r["bat"]["gt"] == 489
        metrics = r["metrics"]
        assert set(metrics) == set(source["columns"]) and all(
            0 <= val <= 100 for val in metrics.values()
        )
        assert all(
            value == read(reference(v))["metrics"][c]
            for c, value in metrics.items()
            if c == "person_AP" or name == CONTROL
        )
        assert r["outputs"]["detect"] == source["control_outputs"][v]["detect"]
        if name == CONTROL:
            assert r["outputs"] == source["control_outputs"][v]
        assert r["points"]["visible"] == 964 and r["mlb"]["gt"] == 256
        assert r["bat"]["groups"] == source["splits"]["development_bbat"]["groups"]
        measures[v] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "metrics": metrics,
            "outputs": r["outputs"],
            "details": {c: r[c] for c in ("ball", "bat", "points", "mlb")},
            "integer_ops": r["integer_ops"],
            "types": r["types"],
        }
    dev, mirror = [measures[v]["metrics"] for v in VIEWS]
    # Use the project's fourth-stage score, not the previous person-only score.
    loss = {v: decision(measures[v]["metrics"], 3, source["all_w8"][v]) for v in VIEWS}

    def mix(a, b):
        return ALPHA * a + (1 - ALPHA) * b

    base = read(reference("dev"))["metrics"]
    label = TRIT if b == 3 else m
    size = cap["qms_bytes"]
    data = dict(
        method=label,
        bits=b,
        variant=TRITS.get(m, ""),
        run=name,
        **{k: dev[k] for k in AP},
        **{"mirror_" + k: mirror[k] for k in AP},
        **{"weighted_" + k: mix(dev[k], mirror[k]) for k in AP},
        **{"delta_" + k: dev[k] - base[k] for k in AP},
        dev_loss=loss["dev"],
        mirror_loss=loss["mirror"],
        selection_loss=mix(loss["dev"], loss["mirror"]),
        **{k: dev[k] for k in source["columns"] if k not in AP},
        **{"mirror_" + k: mirror[k] for k in source["columns"] if k not in AP},
        qms_bytes=size,
        qms_mib=size / 2**20,
        saved_vs_head_w8_pct=100 * (1 - size / source["control_qms_bytes"]),
        saved_vs_full_w8_pct=100 * (1 - size / source["reference_qms_bytes"]),
        head_weight_bytes=cap["head_bytes"],
        zero_pct=100 * hist.get("0", 0) / WIDTH,
        median_layer_rmse_pct=cap["median_layer_rmse_pct"],
        erased_channels=sum(l["erased_channels"] for l in cap["layers"]),
    )
    proof = dict(
        run=name,
        method=label,
        bits=b,
        variant=data["variant"],
        recipe=recipe,
        key=key(name),
        bank_hashes=hashes,
        trimmed_sha256=cap["one_class"]["sha256"],
        model_bytes=cap["one_class"]["model_bytes"],
        qms_sha256=cap["qms_sha256"],
        qms_bytes=size,
        unchanged_sha256=cap["unchanged_sha256"],
        histogram=hist,
        **measures,
    )
    return data, proof


def accounting():
    layer_records = []
    non_head = set()
    raw = []
    for name, (m, b) in CASES.items():
        row = read(WORK / "capacity" / (name + ".json"))
        layers = row["layers"]
        assert len(layers) == LAYERS and sum(a["weights"] for a in layers) == WIDTH
        non_head.add(row["unchanged_sha256"])
        if name == CONTROL:
            for branch in ("box", "class", "keypoints"):
                select = [a for a in layers if a["branch"] == branch]
                count = sum(a["weights"] for a in select)
                raw.append(
                    {
                        "branch": branch,
                        "matrices": len(select),
                        "weights": count,
                        "below_eighth_pct": 100
                        * sum(a["small"] for a in select)
                        / count,
                    }
                )
        for a in layers:
            layer_records.append(dict(run=name, method=TRITS.get(m, m), bits=b, **a))
    assert len(non_head) == 1
    assert [d["matrices"] for d in raw] == [9, 15, 9]
    assert sum(d["weights"] for d in raw) == WIDTH
    return raw, layer_records


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    source = verify_sources()
    back = backbone()
    src, layers = accounting()
    records, proofs = zip(*(checked(n, source) for n in CASES), strict=True)
    trits = [(r, e) for r, e in zip(records, proofs, strict=True) if r["bits"] == 3]
    assert len(trits) == 6
    # Use seven sports metrics and break ties on the trimmed archive before QMS coding.
    winner = min(
        trits, key=lambda t: (t[0]["selection_loss"], t[1]["model_bytes"], t[0]["run"])
    )[0]
    selected = [r for r in records if 4 <= r["bits"] <= 7] + [winner]
    assert len(selected) == 21
    summary = [
        {
            k: r[k]
            for k in (
                "method",
                "bits",
                *AP,
                "variant",
                "mirror_person_AP",
                "mirror_ball_AP",
                "mirror_bat_AP",
                "weighted_ball_AP",
                "weighted_bat_AP",
                "selection_loss",
                "qms_bytes",
                "run",
            )
        }
        for r in selected
    ]
    AUDIT.mkdir(exist_ok=True)
    write_rows(DEST / "backbone.csv", back)
    write_rows(DEST / "results.csv", summary)
    write_rows(AUDIT / "comparison.csv", records)
    write_rows(AUDIT / "layers.csv", layers)
    files = [
        *sorted(HERE.glob("*.py")),
        NECK_CODE / "experiment.py",
        NECK_CODE / "plan.py",
        DEST.parent / "yolo_backbone/code/measure.py",
        ENGINE / "stepwise/screen.py",
        ENGINE / "stepwise/design.py",
        ENGINE / "bitstorage.py",
        ENGINE / "adaptive/data.py",
        ENGINE / "integer_ops.py",
        ENGINE / "final06/trim.py",
        ENGINE / "final06/pose_bundle.py",
    ]
    manifest = dict(
        **source,
        backbone_csv_sha256=sha(DEST / "backbone.csv"),
        results_csv_sha256=sha(DEST / "results.csv"),
        measurement_sources={
            str(p.relative_to(ROOT)): sha(p)
            for p in sorted((WORK / "executed").glob("*.py"))
        },
        source_files={str(p.relative_to(ROOT)): sha(p) for p in files},
        head=src,
        ternary_winner=winner["variant"],
        records=proofs,
    )
    (AUDIT / "evidence.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Verified",
        len(summary),
        "Ball & Bat Head settings,",
        len(back),
        "Backbone settings. Best ternary",
        winner["variant"],
    )
    for r in selected:
        print(
            r["variant"] or r["method"] + str(r["bits"]),
            *(
                f"{r[k]:.4f}"
                for k in (
                    "ball_AP",
                    "bat_AP",
                    "selection_loss",
                    "qms_mib",
                )
            ),
        )


if __name__ == "__main__":
    main()
