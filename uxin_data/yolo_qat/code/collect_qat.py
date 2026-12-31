"""Read immutable receipts into seven C6 models, three means and paired contrasts."""

import csv
import statistics as st
import sys

import numpy as np
import sports
from assess import REGISTRY, check_bundle, freeze
from config import (
    DEST,
    ORIGIN,
    PRIOR,
    PUB,
    SEEDS,
    VIEWS,
    WORK,
    fit_path,
    read,
    score_path,
    sha,
    write,
)
from evidence import publish
from package_qat import INDEX, ROOT, RUNTIME, rank, verify_tree
from pipeline import JOBS, STAGES, person_dir, se, target, validate
from resample_qat import COCO_RAW, COCO_TABLE, coco_detections, dest
from stepwise.design import COLUMNS, decision

BB = ("C6",)
METHODS = ("PTQ", "inherited", "reduced")
PRIMARY = ("person_AP", "ball_AP", "bat_AP", "pose_AP")
COCO_SPORTS = ("coco_ball_AP", "coco_bat_AP")
SENSITIVITY = ("ball_F1", "bat_F1", "endpoints", "mlb_AP", "mlb_F1")
REFERENCE = "w8_w8_w8_w8.json"


def validate_dev(name, view, model):
    assert view == "dev" and VIEWS == ("dev",)
    file = score_path(name, view)
    x = read(file)
    ref = read(ORIGIN / view / REFERENCE)
    assert x["run"] == name and x["qms"] == model["qms"] and x["key"] == model["key"]
    assert x["data"] == ref["data"] and x["view"] == view and x["integer_ops"] > 0
    assert all("float" not in t for t in x["types"])
    assert x["outputs"]["pose"] == sha(WORK / "predictions" / (file.stem + ".bin"))
    if name == "c6ptq":
        baseline = read(PRIOR / "measurements" / ("vh6-" + view + ".json"))
        assert (
            x["metrics"] == baseline["metrics"] and x["outputs"] == baseline["outputs"]
        )
    scores = x["metrics"]
    assert set(scores) == set(COLUMNS) and all(0 <= v <= 100 for v in scores.values())
    return scores, decision(scores, 1, ref["metrics"])


def formal(name, rec, model):
    s = read(sports.result(name))
    assert s["qms"] == model["qms"] and s["run"] == name
    assert (s["bbat"]["images"], s["mlb"]["images"]) == (683, 408)
    assert (
        s["bbat"]["ball"]["gt"],
        s["bbat"]["bat"]["gt"],
        s["bbat"]["points"]["visible"],
    ) == (393, 539, 1064)
    for k in ("bbat", "mlb"):
        assert s[k + "_outputs"] == sha(sports.output(name, k))
        assert s[k + "_ops"] > 0 and all("float" not in t for t in s[k + "_types"])
    assert all(s["real_examples"][cat]["detections"] > 0 for cat in ("ball", "bat"))
    stages = read(JOBS / "complete.json")
    assert stages["cases"] == sha(REGISTRY)
    assert stages["results"][name] == [sha(target(name, p)) for p in STAGES]
    person = validate(name, "crop", rec)
    pose = validate(name, "pose", rec)
    det = read(target(name, "detect"))
    for shape, h in det["shapes"].items():
        assert sha(target(name, "detect").parent / "shapes" / (shape + ".json")) == h
    evidence = dict(
        sports=sha(sports.result(name)),
        sports_source=s["source"],
        sports_outputs=[s[k + "_outputs"] for k in ("bbat", "mlb")],
        real_examples={k: v["detections"] for k, v in s["real_examples"].items()},
        stages=stages["results"][name],
        boxes=det["boxes_sha256"],
        person=sha(person_dir(name) / (se.BASE + "-scores.json")),
        pose=sha(target(name, "pose").with_name(se.BASE + "-scores.json")),
        pose_outputs=read(target(name, "pose"))["outputs"],
        detector_kernels=det["kernels"],
        pose_kernels=read(target(name, "pose"))["kernels"],
        with_fp_opcode=0,
    )
    row = {"person_AP": person["AP"], "pose_AP": pose["AP"], **sports.fields(name, s)}
    for k in (*PRIMARY, *SENSITIVITY):
        assert 0 <= row[k] <= 100
    details = dict(
        person_boxes=person["boxes"],
        person_AP_S=person["AP_S"],
        pose_after_nms=pose["after_nms"],
        ball_FP=s["bbat"]["ball"]["false_positive"],
        ball_FN=s["bbat"]["ball"]["miss"],
        bat_FP=s["bbat"]["bat"]["pred"] - s["bbat"]["bat"]["tp"],
        bat_FN=s["bbat"]["bat"]["gt"] - s["bbat"]["bat"]["tp"],
    )
    for obj, overall in (("person", person), ("pose", pose)):
        for k in ("AP50", "AP75", "AP_M", "AP_L", "F1", "P", "R", "TP", "FP", "FN"):
            details[obj + "_" + k] = overall[k]
    for cat in ("ball", "bat"):
        for k in ("AP50", "AP75"):
            details[cat + "_" + k] = 100 * s["bbat"][cat + "_ap"][k]
    return {k: row[k] for k in (*PRIMARY, *SENSITIVITY)}, details, evidence


def group(rows):
    groups = {
        (b, c): [r for r in rows if (r["backbone"], r["condition"]) == (b, c)]
        for b in BB
        for c in METHODS
    }
    for (_, method), records in groups.items():
        assert [r["seed"] for r in records] == (
            [""] if method == "PTQ" else list(SEEDS)
        )
    return groups


def summarize(rows):
    groups = group(rows)
    keys = [
        k
        for k in rows[0]
        if k not in {"run", "backbone", "condition", "seed", "sha256", "evaluation"}
    ]
    table = []
    confirmation = []
    for (b, c), records in groups.items():
        point = {k: st.mean(r[k] for r in records) for k in keys}
        dev = {
            k + "_sd": st.stdev(r[k] for r in records) if len(records) > 1 else ""
            for k in keys
        }
        delta = {"delta_" + k: v - groups[b, "PTQ"][0][k] for k, v in point.items()}
        table.append(
            dict(
                backbone=b,
                condition=c,
                n=len(records),
                evaluation="no-flip",
                **point,
                **dev,
                **delta,
            )
        )
        if c != "PTQ":
            confirm = [r for r in records if r["seed"] in SEEDS[1:]]
            confirmation.append(
                dict(
                    backbone=b,
                    condition=c,
                    n=len(confirm),
                    evaluation="no-flip",
                    **{k: st.mean(r[k] for r in confirm) for k in keys},
                )
            )
    return table, confirmation


def paired(rows):
    groups = group(rows)
    contrasts = []
    for b in BB:
        for c in METHODS[1:]:
            contrasts.append(((b, c), (b, "PTQ")))
        contrasts.append(((b, "reduced"), (b, "inherited")))
    table = []
    evidence = {}
    for domain, fields in (
        ("person", ("person_AP",)),
        ("pose", ("pose_AP",)),
        ("coco_sports", COCO_SPORTS),
        ("bbat", ("ball_AP", "bat_AP")),
    ):
        # Draw vectors use the same seed, labels, group order and draw count per domain.
        n = 2000 if domain == "bbat" else 10000
        ids = None
        draws = {}
        for r in rows:
            name = r["run"]
            if domain == "bbat":
                src = sports.result(name)
            elif domain == "coco_sports":
                key = read(REGISTRY)["cases"][name]["key"]
                src = COCO_RAW / "scores" / (key + ".json")
            else:
                folder = (
                    person_dir(name)
                    if domain == "person"
                    else target(name, "pose").parent
                )
                src = folder / (se.BASE + "-scores.json")
            path = dest(name, domain)
            evidence[path.stem] = sha(path)
            with np.load(path, allow_pickle=False) as z:
                assert z["source"] == sha(src)
                assert int(z["seed"]) == (1229 if domain == "bbat" else 1213)
                if ids is None:
                    ids = z["ids"]
                np.testing.assert_array_equal(ids, z["ids"])
                units = int(z["groups"])
                assert units == (258 if domain == "bbat" else 5000)
                for field in fields:
                    d = z[field]
                    assert (
                        d.shape == (n + 1,)
                        and np.isfinite(d).all()
                        and abs(d[0] - r[field]) < 1e-7
                    )
                    draws[name, field] = d
        for field in fields:
            means = {
                a: np.mean([draws[r["run"], field] for r in members], axis=0)
                for a, members in groups.items()
            }
            checks = list(contrasts)
            if domain in ("person", "pose"):
                path = dest("reference", domain)
                evidence[path.stem] = sha(path)
                ref = ("system", "reference")
                source = (
                    se.HERE / "scores/reference" / (se.BASE + "-scores.json")
                    if domain == "pose"
                    else se.CMP / "results/s16-main-scores.json"
                )
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(ids, z["ids"])
                    assert int(z["seed"]) == 1213 and int(z["groups"]) == 5000
                    assert z["source"] == sha(source)
                    means[ref] = z[field]
                expected = read(source)["result"]["AP"]
                assert abs(means[ref][0] - expected) < 1e-7
                checks.extend((k, ref) for k in groups)
            for a, b in checks:
                diff = means[a] - means[b]
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                # Retain the original four-contrast correction even after the
                # user removed the other backbone during validation.
                family = a[0] == b[0] and b[1] == "PTQ"
                wide = (
                    np.quantile(diff[1:], [0.025 / 4, 1 - 0.025 / 4])
                    if family
                    else ["", ""]
                )
                table.append(
                    dict(
                        backbone=a[0],
                        condition=a[1],
                        base_backbone=b[0],
                        base_condition=b[1],
                        metric=field,
                        delta=diff[0],
                        low95=lo,
                        high95=hi,
                        low9875=wide[0],
                        high9875=wide[1],
                        resampling_units=units,
                        draws=n,
                    )
                )
    assert len(table) == 24
    publish(PUB / "comparisons.csv", table)
    return evidence


def process(mode):
    plan = freeze()
    detections = coco_detections(plan) if mode == "all" else {}
    verify_tree(RUNTIME)
    with INDEX.open(encoding="utf-8-sig") as f:
        index = {r["profile"]: r for r in csv.DictReader(f)}
    assert set(plan) == set(index) and len(index) == 7
    rows, details, records = [], [], {}
    for n in sorted(plan, key=lambda x: rank(plan, x)):
        rec = plan[n]
        model = check_bundle(n, rec)
        k = index[n]
        assert k["sha256"] == model["qms"] == sha(ROOT / k["weights"])
        assert k["phase"] == rec["condition"] and k["seed"] == str(rec["seed"] or "")
        seed = rec["seed"]
        if seed is not None:
            assert rec["fit_sha"] == sha(fit_path(n))
        group_id = dict(
            evaluation="no-flip",
            run=n,
            backbone=k["backbone"],
            condition=rec["condition"],
            seed=seed or "",
        )
        proof = dict(
            qms=model["qms"],
            manifest=model["manifest"],
            hashes=model["raw"]["bank_hashes"],
        )
        vals = {}
        if mode == "all":
            vals, aux, entry = formal(n, rec, model)
            other = detections[n]
            for field in COCO_SPORTS:
                vals[field] = float(other[field.removeprefix("coco_")])
                assert 0 <= vals[field] <= 100
            entry["coco_detector"] = {
                "predictions": other["predictions_sha256"],
                "boxes": {
                    str(cat): sha(COCO_RAW / "scores" / (rec["key"] + f".{cat}.json"))
                    for cat in (37, 39)
                },
            }
            proof.update(entry)
            details.append(dict(**group_id, **aux))
        scores, loss = validate_dev(n, "dev", model)
        measurements = {"dev_" + col: scores[col] for col in COLUMNS}
        measurements["dev_loss8"] = loss
        proof["dev"] = sha(score_path(n, "dev"))
        records[n] = proof
        rows.append(
            dict(
                **group_id,
                **vals,
                bytes=model["bytes"],
                MiB=model["bytes"] / 2**20,
                **measurements,
                sha256=model["qms"],
            )
        )
    means, confirm = summarize(rows)
    if mode == "all":
        assert read(JOBS / "stage.json")["state"] == "complete"
        publish(DEST / "results.csv", rows)
        publish(PUB / "details.csv", details)
        publish(PUB / "summary.csv", means)
        publish(PUB / "confirmation.csv", confirm)
        resamples = paired(rows)
        write(
            PUB / "validation.json",
            dict(
                plan=read(REGISTRY),
                evaluation="no-flip",
                coco_detection_table_sha256=sha(COCO_TABLE),
                ap_sources={
                    "COCO val2017": ["person_AP", "pose_AP", *COCO_SPORTS],
                    "BBAT": ["ball_AP", "bat_AP"],
                },
                original_pose_AP=read(se.HERE / "reference.json")["scores"]["AP"],
                original_person_AP=read(se.CMP / "results/s16-main-scores.json")[
                    "result"
                ]["AP"],
                runtime=sha(RUNTIME / "SHA256SUMS"),
                system_source=sha(
                    target("c6ptq", "detect").parents[2] / "sources.json"
                ),
                w8={view: read(ORIGIN / view / REFERENCE)["metrics"] for view in VIEWS},
                records=records,
                resamples=resamples,
            ),
        )
    else:
        publish(WORK / "preview" / "results.csv", rows)
        publish(WORK / "preview" / "summary.csv", means)
    for r in means:
        print(
            r["backbone"],
            r["condition"],
            *(
                f"{r[k]:.4f}"
                for k in (
                    PRIMARY
                    if mode == "all"
                    else ("dev_person_AP", "dev_ball_AP", "dev_bat_AP")
                )
            ),
        )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["dev"])
    process(sys.argv[1] if sys.argv[1:] else "all")
