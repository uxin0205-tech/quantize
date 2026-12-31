"""Link each AP value to the measured policy, input IDs, decoded model and size."""

import csv
import json
import math
from functools import lru_cache

from plan import (
    AP,
    BACK_CODE,
    BASE,
    BITS,
    DEST,
    ENGINE,
    FAMILIES,
    HERE,
    NAMES,
    ORIGIN,
    ROOT,
    TERNARY,
    VIEWS,
    WORK,
    ZONES,
    bank_path,
    code,
    digest,
    key,
    read,
    result_path,
)

AUDIT = DEST / "audit"
DESIGN = read(ORIGIN / "design.json")
RULES = DESIGN["design"]
PROTOCOL = digest(ORIGIN / "design.json")
CONTROLS = {v: read(result_path("backbone", "w8", v)) for v in VIEWS}
CONTROL = CONTROLS["dev"]
SYSTEM = read(ENGINE / "runs/final06/system/sources.json")["base"]
INDEX = read(ORIGIN / "decisions/free-1.json")
OLD = {r["key"]: r for r in [INDEX["control"], *INDEX["ranking"]]}
ALPHA = RULES["original_weight"]
SCORES = RULES["columns"]
TRIT = "三元權重"


def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_file(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


@lru_cache(None)
def spec(name):
    if name == "w8":
        return dict(sha256=CONTROL["bank_hashes"]["w8"], bits=8, regions=list(ZONES))
    folder = bank_path(name)
    s = read(folder / "spec.json")
    assert s["id"] == name and s["tag"] == "s16"
    assert s["sha256"] == digest(folder / "ints.npz")
    assert s["base_sha256"] == spec("w8")["sha256"]
    assert s["recipe"].get("protocol", s["recipe"].get("source")) == PROTOCOL
    assert s["recipe"]["seed"] == RULES["training_seed"]
    return s


def original_loss(metrics, view):
    # Original stage 1-2 tie-breaker and loss, separate from the plotted AP.
    ref = CONTROLS[view]["metrics"]
    drops = [max(0.0, ref[k] - metrics[k]) for k in SCORES]
    return sum(drops) / len(drops) + RULES["worst_weight"] * max(drops)


def checked(zone, method, bits, weights):
    name = "w8" if bits == 8 else code(zone, method, bits)
    config = key(zone, name)
    assert spec(name)["bits"] == bits and zone in spec(name)["regions"]
    parts = config.split("_")
    hashes = {m: spec(m)["sha256"] for m in set(parts)}
    size = read(WORK / "capacity" / f"{zone}-{config}.json")
    assert size["key"] == config and size["bank_hashes"] == hashes
    assert size["stream_bytes"] * 8 == bits * size["weights"]
    assert size["weights"] == weights["source"]["weights"]
    if bits == 3:
        assert set(size["histogram"]) == {"-1", "0", "1"}
    state = weights["methods"][name]
    views = {}
    losses = {}
    evidence = {}
    for v in VIEWS:
        path = result_path(zone, name, v)
        row = read(path)
        assert row["model"] == "s16" and row["key"] == config and row["view"] == v
        assert row["policy"] == dict(zip(ZONES, parts, strict=True))
        assert row["bank_hashes"] == hashes and row["data"] == CONTROL["data"]
        assert row["one_class"]["sha256"] == size["payload"]
        assert (
            row["payload_sha256"] == row["one_class"]["source_sha256"] == size["source"]
        )
        assert row["one_class"]["model_bytes"] == size["raw"]
        assert row["one_class"]["removed_parameters"] == 60909
        assert row["ball"]["gt"] == 362 and row["bat"]["gt"] == 489
        metrics = row["metrics"]
        assert set(metrics) == set(SCORES) and all(
            0 <= x <= 100 for x in metrics.values()
        )
        if path.parent.parent == ORIGIN:
            ref = OLD[path.stem]
            assert digest(path) == ref["raw"][v] and ref["payload"] == size["payload"]
            assert row["identity"] == INDEX["identity"]
        if zone == "backbone" and method == "aware":
            assert metrics == read(ORIGIN / v / "aware_w8_w8_w8.json")["metrics"]
        views[v] = metrics
        losses[v] = original_loss(metrics, v)
        evidence[v] = dict(
            path=str(path.relative_to(ROOT)), sha256=digest(path), metrics=metrics
        )
    score = ALPHA * losses["dev"] + (1 - ALPHA) * losses["mirror"]
    if zone == "backbone" and name.startswith("v"):
        assert math.isclose(OLD[config[1:]]["score"], score, abs_tol=1e-10)
    label = TRIT if bits == 3 else method
    record = dict(
        zone=zone,
        method=label,
        bits=bits,
        variant=NAMES.get(method, ""),
        run=name,
        **{a: views["dev"][a] for a in AP},
        **{"mirror_" + a: views["mirror"][a] for a in AP},
        **{
            "weighted_" + a: ALPHA * views["dev"][a] + (1 - ALPHA) * views["mirror"][a]
            for a in AP
        },
        selection_loss=score,
        qms_bytes=size["qms_bytes"],
        model_bytes=size["raw"],
        zone_weight_bytes=size["stream_bytes"],
        used_codes=size["used_codes"],
        zero_pct=100 * size["zeros"] / size["weights"],
        median_layer_relative_rmse_pct=100 * state["median_relative_rmse"],
        erased_channels=state["lost_channels"],
    )
    proof = dict(
        zone=zone,
        method=label,
        bits=bits,
        variant=record["variant"],
        key=config,
        bank_hashes=hashes,
        trimmed_sha256=size["payload"],
        qms_sha256=size["qms_sha256"],
        qms_bytes=size["qms_bytes"],
        decoded_zone_sha256=state["decoded_sha256"],
        layers=size["layers"],
        weights=size["weights"],
        histogram=size["histogram"],
        selection_loss=score,
        **evidence,
    )
    return record, proof


def verify_design():
    src = SYSTEM["inputs"]["s16"]
    assert src["w8_sha256"] == spec("w8")["sha256"]
    assert src["source_sha256"] == digest(ENGINE.parent / "system" / src["source"])
    assert __debug__ and list(ZONES) == RULES["zones"] and ALPHA == 0.65
    assert list(TERNARY[:-1]) == RULES["ternary"]
    assert INDEX["stage"] == 1 and INDEX["zone"] == "backbone"
    assert INDEX["identity"]["design"] == PROTOCOL
    assert INDEX["identity"]["bank"] == digest(ORIGIN / "calibration.json")
    for name, checksum in DESIGN["sources"].items():
        assert digest(ENGINE / name) == checksum
    for name, checksum in DESIGN["code"].items():
        assert digest(ENGINE / "stepwise" / name) == checksum
    for name, checksum in DESIGN["legacy"].items():
        assert (
            digest(ENGINE.parent / "yolo/yolo_quantize/src/yolo_quantize" / name)
            == checksum
        )
    data = CONTROL["data"]
    assert (data["person"], data["person_annotations"], data["bbat"], data["mlb"]) == (
        384,
        827,
        600,
        256,
    )
    splits = read(ORIGIN / "splits.json")
    assert not any(r["common"] for k in ("pixels", "bbat_groups") for r in splits[k])
    return {k: v for k, v in splits["sets"].items() if not k.startswith("formal")}


def prior_trits():
    rows = [r for r in INDEX["ranking"] if r["method"] in TERNARY]
    assert len(rows) == 5
    for r in rows:
        for v in VIEWS:
            path = ORIGIN / v / (r["key"] + ".json")
            assert digest(path) == r["raw"][v]
            assert math.isclose(
                original_loss(read(path)["metrics"], v), r[v], abs_tol=1e-10
            )
        assert math.isclose(
            ALPHA * r["dev"] + (1 - ALPHA) * r["mirror"], r["score"], abs_tol=1e-10
        )
    assert min(rows, key=lambda r: r["score"])["method"] == "aware"
    return {NAMES[r["method"]]: r["score"] for r in rows}


def h_evidence():
    """The previous N7 search explains the choice of H, never its new C6 AP."""
    path = ORIGIN / "decisions/free-2.json"
    old = read(path)
    assert old["start"] == "n7_w8_w8_w8" and old["zone"] == "neck"
    assert old["identity"] == INDEX["identity"]
    recipe = spec("nh5")["recipe"]
    assert recipe["parent"] == "vw5" and recipe["roi_weight"] == 0.5
    assert recipe["cross_group"] and recipe["verified_controls"] == ["vj4", "vh4"]
    ranks = {}
    for bits in (6, 7):
        rows = [r for r in old["ranking"] if r["bits"] == bits]
        rows.sort(key=lambda r: (r["score"], r["model_bytes"], r["method"]))
        index = next(i for i, r in enumerate(rows) if r["method"] == f"h{bits}")
        assert index == (0 if bits == 6 else 1)
        ranks[str(bits)] = dict(
            rank=index + 1, candidates=len(rows), loss=rows[index]["score"]
        )
    return dict(
        previous_backbone="N7",
        previous_results_sha256=digest(path),
        previous_rank=ranks,
        current_backbone="C6",
        H5=recipe,
    )


def collect(zone):
    weights = read(WORK / f"{zone}-weights.json")
    variants = TERNARY if zone == "neck" else ("aware", "trif")
    cases = (
        [("W", 8)]
        + [(m, b) for m in FAMILIES[zone] for b in BITS]
        + [(v, 3) for v in variants]
    )
    rows, proofs = zip(*(checked(zone, m, b, weights) for m, b in cases), strict=True)
    baseline = rows[0]
    candidates = [r for r in rows if r["bits"] == 3]
    best = min(
        candidates, key=lambda r: (r["selection_loss"], r["model_bytes"], r["run"])
    )
    chosen = [r for r in rows if 4 <= r["bits"] <= 7] + [best]
    expected = len(FAMILIES[zone]) * len(BITS) + 1
    assert len(chosen) == len({(r["method"], r["bits"]) for r in chosen}) == expected
    existing = BACK_CODE.parent / "results.csv"
    if zone == "backbone" and existing.is_file():
        with existing.open(encoding="utf-8-sig") as f:
            ref = {r["run"]: r for r in csv.DictReader(f)}
        for row in chosen:
            prior = ref[row["run"]]
            assert (
                prior["method"] == row["method"] and int(prior["bits"]) == row["bits"]
            )
            assert all(float(prior[k]) == row[k] for k in AP)
    return dict(
        control=baseline,
        chosen=chosen,
        proofs=proofs,
        source=weights["source"],
        ternary=dict(selected=best["variant"], candidates=candidates),
    )


def main():
    sets = verify_design()
    screens = {z: collect(z) for z in BASE}
    details = []
    summary = {}
    AUDIT.mkdir(exist_ok=True)
    for zone, dataset in screens.items():
        rows = dataset["chosen"]
        base = dataset["control"]
        data = []
        for r in rows:
            data.append(
                {k: r[k] for k in ("method", "bits", *AP, "variant", "qms_bytes")}
            )
        csv_file(DEST / f"{zone}.csv", data)
        for r in [base, *rows]:
            delta = {"delta_" + k: r[k] - base[k] for k in AP}
            details.append(
                dict(
                    **r,
                    **delta,
                    saved_qms_pct=100 * (1 - r["qms_bytes"] / base["qms_bytes"]),
                )
            )
        summary[zone] = dict(
            source=dataset["source"],
            control=base,
            ternary=dataset["ternary"],
            records=dataset["proofs"],
        )
        print(zone, len(rows), "rows, selected", dataset["ternary"]["selected"])
    csv_file(AUDIT / "comparison.csv", details)
    sources = [
        *sorted(HERE.glob("*.py")),
        BACK_CODE / "measure.py",
    ]
    meta = dict(
        model="S16",
        system_commit=SYSTEM["commit"],
        input_model=SYSTEM["inputs"]["s16"],
        design_sha256=PROTOCOL,
        data=CONTROL["data"],
        splits=sets,
        protocol={
            k: RULES[k]
            for k in (
                "zones",
                "training_seed",
                "calibration_per_source",
                "fitting_steps",
                "columns",
                "A",
                "views",
                "original_weight",
                "worst_weight",
                "rank",
            )
        },
        backbone_ternary_shortlist=prior_trits(),
        neck_h=h_evidence(),
        source_files={str(f.relative_to(ROOT)): digest(f) for f in sources},
        **summary,
    )
    json_file(AUDIT / "evidence.json", meta)


if __name__ == "__main__":
    main()
