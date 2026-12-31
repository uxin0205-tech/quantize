"""Join class AP, exact model identities, quantization deltas and aligned weights."""

import csv
import statistics as stat

import bbat
from report_layout import FILES, SPECS, csv_name
from study import (
    AP,
    CONTROL,
    FLOORS,
    FULL,
    GROUPS,
    IMAGES,
    NAMES,
    PLAN,
    WORK,
    read,
    sha,
    write,
)

SCORES = WORK / "scores"
REPORT = bbat.LOCAL / "edition"
DEST = REPORT / "yolo_coco"
C5 = "vp5_nh5_vp7_vh6"
ZONES = ("backbone", "neck", "detect", "pose")
POINTS = ["fp32", FULL, "vp6_w8_w8_w8", "vp6_nh5_w8_w8", "vp6_nh5_vp7_w8", CONTROL, C5]
TITLES = [
    "FP32",
    "All W8",
    "Backbone C6",
    "Neck H5",
    "Person Head C7",
    "Ball & Bat Head H6",
    "Backbone C5",
]


def putcsv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_label(key):
    if key == "fp32":
        return "FP32"

    def name(raw):
        if "q12" in raw:
            return "H5 QAT ×1"
        if "d20s" in raw:
            return "H5 QAT ×1/20"
        if raw.startswith("z"):
            return raw[1:3].upper() + " + Z1FP"
        if raw.endswith("trif3"):
            return "Tri+"
        if raw == "w8":
            return "W8"
        return raw[1:].upper().replace("P", "C")

    return " / ".join(name(s) for s in key.split("_"))


def details(key, plan, weights, scores):
    fp = weights["fp32"]
    origin = key == "fp32"
    q = fp if origin else weights["models"][key]
    b = fp["checkpoint_bytes"] if origin else q["qms_bytes"]
    d = scores[key]["metrics"]
    out = {
        "key": key,
        "configuration": model_label(key),
        "person_dataset": "COCO val2017",
        "person_images": 5000,
        "ball_bat_dataset": "BBAT search-val",
        "ball_bat_images": 600,
        "flip": False,
        "person_floor": FLOORS[0],
        "ball_bat_floor": FLOORS[1],
    }
    for name in AP:
        k = name + "_AP"
        out["fp32_" + k] = scores["fp32"]["metrics"][k]
        out[k] = d[k]
        out["delta_" + k] = d[k] - out["fp32_" + k]
    out["file_format"] = "PT" if origin else "QMS"
    out["file_bytes"] = b
    out["qms_bytes"] = "" if origin else b
    out["file_MB"] = b / 1e6
    out["delta_file_bytes"] = b - fp["checkpoint_bytes"]
    out["file_reduction_pct"] = 100 * (1 - b / fp["checkpoint_bytes"])
    out["compression_ratio"] = fp["checkpoint_bytes"] / b
    out["aligned_fp32_parameter_bytes"] = fp["matched_bytes"]
    out["parameter_bytes_before_qms"] = (
        fp["matched_bytes"] if origin else q["payload_bytes"]
    )
    out["conv_weights"] = fp["weights"]
    out["conv_bytes"] = fp["weights"] * 4 if origin else q["grid_bytes"]
    out["conv_reduction_pct"] = 100 * (1 - out["conv_bytes"] / (fp["weights"] * 4))
    for m in ("mae", "rmse", "rel_l2_pct", "max_error", "nonidentical"):
        out[m] = 0 if origin else q[m]
    out["zeros"] = sum(fp["zeros"].values()) if origin else q["zeros"]
    out["zero_pct"] = 100 * out["zeros"] / fp["weights"]
    out.update({k: v for k, v in d.items() if k not in out})
    out["file_sha256"] = plan["fp32"] if origin else plan["models"][key]["qms_sha256"]
    out["person_predictions_sha256"] = scores[key]["predictions_sha256"]
    out["ball_bat_predictions_sha256"] = scores[key]["bbat"]["output_sha256"]
    return out


def control(group, entry, series):
    if group in GROUPS[:4]:
        return series[0]["key"]
    if group == "z1fp":
        return next(
            r["key"]
            for r in series
            if r["bits"] == entry["bits"] and r["method"] == entry["method"][0]
        )
    return CONTROL if entry["bits"] == 6 else C5


def by_series(group, plan, models):
    series = plan["series"][group]
    if group == "qat":
        # Only active C6 runs go to yolo_qat/. The full measurement ledger
        # still accounts for every model in the frozen two-backbone protocol.
        series = [r for r in series if r["bits"] == 6]
        assert len(series) == 7
    result = []
    for entry in series:
        baseline = control(group, entry, series)
        ref = models[baseline]
        row = models[entry["key"]]
        delta = {"vs_control_" + n + "_AP": row[n + "_AP"] - ref[n + "_AP"] for n in AP}
        result.append(
            {
                **entry,
                "variant": "Tri+" if entry["method"] == "Tri+" else "",
                **row,
                "control_key": baseline,
                **delta,
                "vs_control_file_bytes": row["file_bytes"] - ref["file_bytes"],
            }
        )
    return result


def audit(plan, scores, weights):
    assert len(scores) == 103 and set(scores) == {"fp32", *plan["models"]}
    for key, r in scores.items():
        assert r["key"] == key and r["images"] == 5000 and r["flip"] is False
        assert r["inputs_sha256"] == sha(IMAGES) and r["plan_sha256"] == sha(PLAN)
        if key != "fp32":
            assert (
                r["payload"] == plan["models"][key]["trimmed_sha256"]
                and r["integer_probe"]
            )
            assert (
                plan["models"][key]["qms_bytes"] == weights["models"][key]["qms_bytes"]
            )
        assert all(0 <= r["metrics"][n + "_AP"] <= 100 for n in AP)
    # Integer predictions must be bit-exact with independently saved B1 outputs.
    # The FP32 archive ran with a different PyTorch/cuDNN/OpenCV stack. Retain
    # that comparison separately and never substitute the historical score.
    fp = scores["fp32"]
    assert fp["checkpoint"] == plan["fp32"]
    assert fp["predictions_sha256"] == read(WORK / "fp32_check.json")["predictions"]
    for key in [FULL, CONTROL, C5]:
        r = scores[key]
        assert r["person_check"]["identical"]
        assert abs(r["metrics"]["person_AP"] - r["person_check"]["person_AP"]) < 1e-7, (
            key
        )
    for name, fixed in [
        ("personhead", ("ball", "bat")),
        ("bbathead", ("person",)),
        ("z1fp", ("person",)),
    ]:
        for field in fixed:
            for suffix in ("_AP", "_AP50", "_AP75", "_boxes"):
                assert (
                    len(
                        {
                            scores[r["key"]]["metrics"][field + suffix]
                            for r in plan["series"][name]
                        }
                    )
                    == 1
                )
    # Ternary choices, controls and all 4-to-7-bit curves were frozen upstream.
    for i, group in enumerate(GROUPS[:4]):
        part = plan["series"][group]
        assert part[0]["bits"] == 8
        for b in [4, 5, 6, 7]:
            assert {r["method"] for r in part if r["bits"] == b} == set(SPECS[:-1]) - (
                {"H"} if i == 0 else set()
            )
        assert [r["method"] for r in part if r["bits"] == 3] == ["Tri+"]


def regions(weights):
    result = []
    fp = weights["fp32"]
    for key in ["fp32", *weights["models"]]:
        for i, zone in enumerate(ZONES):
            n = fp["per_region"][zone]
            w = (
                weights["models"][key]["zones"][zone]
                if key != "fp32"
                else {
                    "weights": n,
                    "grid_bytes": n * 4,
                    "zeros": fp["zeros"][zone],
                    "mae": 0,
                    "rmse": 0,
                    "max_error": 0,
                    "rel_l2_pct": 0,
                    "nonidentical": 0,
                }
            )
            assert w["weights"] == n
            result.append(
                dict(
                    key=key,
                    configuration=model_label(key),
                    region=NAMES[i],
                    fp32_conv_bytes=n * 4,
                    **w,
                    zero_pct=100 * w["zeros"] / n,
                    conv_reduction_pct=100 * (1 - w["grid_bytes"] / (4 * n)),
                )
            )
    return result


def qat_summary(series):
    result = []
    for b in sorted({r["bits"] for r in series}, reverse=True):
        for m in ("PTQ", "inherited", "reduced"):
            group = [r for r in series if r["bits"] == b and r["method"] == m]
            assert len(group) == (1 if m == "PTQ" else 3)
            row = dict(
                backbone=f"C{b}",
                method=m,
                seeds=len(group),
                person_dataset="COCO val2017",
                person_images=5000,
                ball_bat_dataset="BBAT search-val",
                ball_bat_images=600,
                flip=False,
            )
            for k in (*[n + "_AP" for n in AP], "file_MB", "rel_l2_pct"):
                vals = [r[k] for r in group]
                row[k] = stat.mean(vals)
                row[k + "_sd"] = stat.stdev(vals) if len(vals) > 1 else ""
                if k.endswith("_AP"):
                    row["delta_" + k] = stat.mean(r["delta_" + k] for r in group)
                    row["vs_ptq_" + k] = stat.mean(r["vs_control_" + k] for r in group)
            result.append(row)
    return result


def combine(plan):
    """Only take person metrics from COCO. Each BBAT row has its own score receipt."""
    refs = bbat.originals()
    data = {}
    blobs = {}
    for k in ["fp32", *plan["models"]]:
        person = read(SCORES / (k + ".json"))
        sport = read(bbat.RECEIPTS / (k + ".json"))
        assert sport["key"] == k and sport["dataset"] == "BBAT"
        assert sport["images"] == 600 and sport["split"] == "search-val"
        assert sport["flip"] is False and sport["inputs_sha256"] == sha(bbat.INPUTS)
        assert sport["plan_sha256"] == sha(PLAN)
        source = sport["source"]
        if source not in blobs:
            blobs[source] = sha(bbat.RAW / (source + ".npy"))
        assert sport["output_sha256"] == blobs[source]
        if k != "fp32":
            for field, value in refs[k]["metrics"].items():
                assert abs(value - sport["metrics"][field]) < 1e-7
            if source != k:
                origin = read(SCORES / (source + ".json"))
                assert all(
                    person["region_digests"][i] == origin["region_digests"][i]
                    for i in (0, 1, 3)
                )
            sport["original_reports"] = refs[k]["reports"]
        metrics = {
            name: val
            for name, val in person["metrics"].items()
            if name.startswith("person_")
        }
        assert len(metrics) == 4 and len(sport["metrics"]) == 8
        metrics.update(sport.pop("metrics"))
        data[k] = {**person, "metrics": metrics, "bbat": sport}
    return data


def build():
    plan = read(PLAN)
    weights = read(WORK / "weights.json")
    scores = combine(plan)
    audit(plan, scores, weights)
    models = {k: details(k, plan, weights, scores) for k in scores}
    rows = {g: by_series(g, plan, models) for g in GROUPS}
    summary = [dict(stage=t, **models[k]) for t, k in zip(TITLES, POINTS, strict=True)]
    putcsv(DEST / "results.csv", list(models.values()))
    putcsv(DEST / "summary.csv", summary)
    putcsv(DEST / "weights_by_region.csv", regions(weights))
    putcsv(DEST / "qat_summary.csv", qat_summary(rows["qat"]))
    for i, (g, f) in enumerate(zip(GROUPS, FILES, strict=True)):
        # Keep W8 as the first row of the numeric tables. It is never labelled FP32.
        filename = csv_name(g)
        putcsv(REPORT / f / filename, rows[g])
        if 0 < i < 4:
            putcsv(REPORT / f / "backbone.csv", rows["backbone"])
    check = read(WORK / "fp32_check.json")
    check["independent_AP"] = {"person_AP": check["independent_AP"]["person_AP"]}
    write(
        DEST / "audit.json",
        dict(
            protocol=dict(
                models=plan["models"],
                series=plan["series"],
                flip=False,
                person=dict(
                    dataset="COCO val2017",
                    images=5000,
                    category=1,
                    annotations=plan["annotations"],
                    threshold=FLOORS[0],
                ),
                ball_bat=dict(
                    dataset="BBAT search-val",
                    images=600,
                    groups=232,
                    categories=["ball", "bat"],
                    threshold=FLOORS[1],
                    order=bbat.ORDER,
                    inputs_sha256=sha(bbat.INPUTS),
                ),
            ),
            inputs_sha256=sha(IMAGES),
            plan_sha256=sha(PLAN),
            fp32=weights["fp32"],
            fp32_person_check=check,
            measurements={
                k: {
                    "metrics": s["metrics"],
                    "flip": False,
                    "person": {
                        f: v for f, v in s.items() if f not in {"bbat", "metrics"}
                    },
                    "ball_bat": s["bbat"],
                }
                for k, s in scores.items()
            },
        ),
        mutable=True,
    )
    return models, rows


if __name__ == "__main__":
    build()
