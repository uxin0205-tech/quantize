"""Separate post hoc, matched label-repair analysis. Never infer causality from old scores."""

import argparse

import numpy as np

from bitstorage import decode_groups
from final06 import extension_ball
from final06.protocol import ROOT, read, sha, write
from final06.system_eval import HERE, LABELS, scoring

from . import catalog, coverage
from .calibrate import CAL, CONFIG, FIT, FULL, OLD, local_bank, model
from .control import OUT
from .estimate import DRAWS, Y_ARCHIVE, cache_dir, human, proof, resample
from .estimate import ROOT as RESULTS
from .plan import YOLO
from .resampling import sampled, verified
from .rom_binding import binding
from .share import DATA, SHARE, Y, save_table

DELIVER = SHARE / Y / "data"
GROUPS = {
    "neck": ("f4", "j4", "h4", "n4", "t4"),
    "backbone": ("t7",),
    "detect": ("t6", "t7"),
}


def geometry():
    from .figures import grounding
    from .share import write_figure

    labels = read(CAL / "labels.json")
    att = read(YOLO / "mask.json")
    if (
        att["labels"] != sha(CAL / "labels.json")
        or att["cache"] != sha(YOLO / "cache/index.json")
        or att["source"] != labels["sets"][1]["images_sha256"]
    ):
        raise ValueError("Cannot pair mask and label data")
    save_table(DELIVER / "label-check.csv", labels["sets"])
    save_table(DELIVER / "mask-check.csv", att["rows"])
    write_figure(Y, "labels", grounding(labels, att))
    plan = read(CAL / "plan.json")
    if (
        plan["count"] != 14
        or sha(CAL / "labels.json")
        != plan["inputs"][str((CAL / "labels.json").relative_to(ROOT))]
    ):
        raise ValueError("Changed calibration")
    write(
        DATA / "calibration.json",
        {
            "plan": sha(CAL / "plan.json"),
            "labels": sha(CAL / "labels.json"),
            "n": plan["count"],
            "label_file": labels["annotation_file"],
            "reference": labels["annotations_sha256"],
            "unique_images": labels["unique_images"],
            "unique_boxes": labels["unique_person_boxes"],
            "targets": att["targets_sha256"],
            "masks": sha(YOLO / "mask.json"),
            "schedule": [
                {"env": e, "action": args[1], "input": args[2]}
                for e, _, args, _ in plan["jobs"]
            ],
        },
        mutable=True,
    )


def ledger():
    p = OUT / "calibration-plan.json"
    design = read(p)
    declared = read(CAL / "plan.json")["jobs"]
    state = read(OUT / "calibration-queue.json")
    if (
        not state.get("end")
        or state["active"]
        or state["plan"] != sha(p)
        or design["protocol"] != sha(OUT / "protocol.json")
        or len(declared) != 14
    ):
        raise ValueError("Missing verification")
    for name, digest in design["sources"].items():
        if sha(ROOT / "study27" / (name + ".py")) != digest:
            raise ValueError("Stale calibration source")
    rows = []
    for job, rule, expected in zip(
        state["jobs"], design["jobs"], declared, strict=True
    ):
        if (
            any(job[k] != v for k, v in rule.items())
            or [rule[k] for k in ("env", "module", "args", "result")] != expected
            or job["status"] != "done"
            or sha(ROOT / job["result"]) != job["sha256"]
        ):
            raise ValueError("Incorrect job")
        row = {
            "env": job["env"],
            "action": job["args"][1],
            "input": job["args"][2],
            "state": job["status"],
            "sha256": job["sha256"],
            "elapsed": job["elapsed"],
        }
        if job["env"] != "cpu":
            row.update(catalog.receipt(job))
        rows.append(row)
    save_table(DATA / "calibration-jobs.csv", rows)
    return len(rows)


def moments(baseline="replay", updated="correct"):
    rows = []
    folders = [OLD if v == "archive" else CAL / v for v in (baseline, updated)]
    meta = [read(f / "moments_1220/summary.json") for f in folders]
    for k in ("n", "seed", "input_hash", "source"):
        if meta[0][k] != meta[1][k]:
            raise ValueError("Unpaired moments")
    for domain in ("person", "bbat", "mlb"):
        paths = [root / "moments_1220" / (domain + ".npz") for root in folders]
        for p, r in zip(paths, meta, strict=True):
            if sha(p) != r["data"][domain]["sha256"]:
                raise ValueError("Corrupt moments")
        with (
            np.load(paths[0], allow_pickle=False) as a,
            np.load(paths[1], allow_pickle=False) as b,
        ):
            if set(a) != set(b):
                raise ValueError(domain)
            for view in ("global", "roi"):
                for field in ("H", "mu"):
                    prefix = "_" + view + "_" + field
                    count = diff = 0
                    base = delta = 0.0
                    for k in a:
                        if not k.endswith(prefix):
                            continue
                        left, right = a[k], b[k]
                        exp, exp2 = a[k + "_e"], b[k + "_e"]
                        if not np.array_equal(left, right) or not np.array_equal(
                            exp, exp2
                        ):
                            diff += 1
                        dims = (-1,) + (1,) * (left.ndim - 1)
                        first = np.ldexp(left.astype(float), -exp.reshape(dims))
                        second = np.ldexp(right.astype(float), -exp2.reshape(dims))
                        delta += float(np.square(second - first).sum())
                        base += float(np.square(first).sum())
                        count += 1
                    if count != 153 or base <= 0:
                        raise ValueError("Incomplete paired window statistics")
                    rows.append(
                        {
                            "before": baseline,
                            "after": updated,
                            "domain": domain,
                            "window": view,
                            "quantity": field,
                            "layers": count,
                            "changed_layers": diff,
                            "relative_norm": float(np.sqrt(delta / base)),
                        }
                    )
    return rows


def weights(before, after):
    units = []
    for zone, methods in GROUPS.items():
        for m in methods:
            first = before.data(m)
            second = after.data(m)
            codes = groups = scales = count = 0
            for k, z in before.matrices.items():
                if zone != z:
                    continue
                n = int(np.prod(before.entries[k]["shape"]))
                left, right = [decode_groups(batch[k], n) for batch in (first, second)]
                if not np.array_equal(
                    first[k].get("alphabet"), second[k].get("alphabet")
                ):
                    raise ValueError("The weight codebook changed")

                def step(fields):
                    g = fields["mult"].astype(float)
                    return np.ldexp(
                        np.where(g < 0, -g / 16, g), -int(fields["shift"].item())
                    )

                codes += int(np.sum(left["grid"] != right["grid"]))
                count += n
                groups += left["mult"].size
                scales += int(np.sum(step(left) != step(right)))
            units.append(
                {
                    "region": zone,
                    "method": m,
                    "weights": count,
                    "changed_codes": codes,
                    "changed_code_pct": 100 * codes / count,
                    "groups": groups,
                    "changed_scales": scales,
                    "changed_scale_pct": 100 * scales / groups,
                }
            )
    return units


def diagnostics():
    impact = moments()
    for r in impact:
        sensitive = r["domain"] == "person" and r["window"] == "roi"
        if sensitive != (r["relative_norm"] > 1e-5):
            raise ValueError(("Investigate non-spatial changes", r))
    save_table(DELIVER / "paired-moments.csv", moments("archive", "replay") + impact)
    measurement = read(CAL / "local.json")
    for version, digest in measurement["sources"].items():
        if digest != sha(CAL / version / "results.json"):
            raise ValueError("Changed local experiment")
    if len(measurement["layers"]) != 120 or measurement["images"] != 128:
        raise ValueError("Incomplete diagnostic rows")
    save_table(DELIVER / "local-error.csv", measurement["summary"])
    layer_data = []
    for name, row in measurement["layers"].items():
        for method, err in row["errors"].items():
            layer_data.append(
                {
                    "layer": name,
                    "zone": row["zone"],
                    "method": method,
                    "global_energy": row["reference"][0],
                    "person_energy": row["reference"][1],
                    "global_squared_error": err[0],
                    "person_squared_error": err[1],
                }
            )
    save_table(RESULTS / "local-layers.csv", layer_data)
    code_changes = weights(local_bank("replay"), local_bank())
    save_table(DELIVER / "changed-weights.csv", code_changes)
    r = read(CAL / "replay/results.json")
    matches = {m: s["identical_to_archive"] for m, s in r["bank"].items()}
    if set(matches) != set(FIT + FULL):
        raise ValueError("Missing source method")
    return {
        "replayed_bytes_identical": matches,
        "max_abs_normalized_squared_error": max(
            max(x["check"]) for x in measurement["layers"].values()
        ),
        "changed": code_changes,
        "statistics": impact,
    }


def sports(det):
    path = (
        (extension_ball.OUT if det == "compact" else CAL) / "baseball" / (det + ".json")
    )
    r = read(path)
    b, m = r["bbat"], r["mlb"]
    if (b["images"], m["images"], m["ball"]["threshold"]) != (683, 408, 0.275) or r[
        "qms"
    ] != read(HERE / "detections" / det / "proof.json")["qms"]:
        raise ValueError("Mismatched baseball data")
    return {
        "BBAT_ball_AP": 100 * b["ball_ap"]["AP50_95"],
        "BBAT_bat_AP": 100 * b["bat_ap"]["AP50_95"],
        "MLB_ball_F1": 100 * m["ball"]["f1"],
        "sports_sha256": sha(path),
    }


def scores(det):
    scorer = scoring()[1]
    entry = proof(det, "w6467")
    code = entry["code"]
    row, assoc = coverage.measure(det, "w6467")
    entry.update(human(det, scorer))
    path = (ROOT / "runs/final06/thesis" if det in Y_ARCHIVE else YOLO) / "person" / det
    pixels = sha(HERE / "detections" / det / "boxes.json")
    a, _, digest = verified(
        path, pixels, LABELS.with_name("instances_val2017.json"), scorer.weighted_ap
    )
    person = sampled("person-" + det, a, digest, scorer.weighted_ap)
    ids, truth, draws, sig = resample(
        code, scorer.weighted_ap, cache_dir=cache_dir(code)
    )
    if (
        entry["AP"] != row["AP"]
        or abs(draws[0, 0] - entry["AP"]) > 1e-7
        or sig != entry["matches"]
        or not np.array_equal(ids, a["image_ids"])
        or len(ids) != 5000
        or abs(person[0] - entry["person_AP"]) > 1e-7
    ):
        raise ValueError("Different AP or image order")
    entry.update({k: row[k] for k in ("matched", "hit", "recall50", "reached75")})
    return entry, (ids, truth, a["gt"]), {"person": person, "pose": draws[:, 0]}, assoc


def paired():
    rows = []
    deltas = []
    draws = {}
    diagnostic = []
    bindings = []
    for det, (ref, key) in CONFIG.items():
        path, m = model(det)
        old, ids, before, base = scores(ref)
        new, ids2, after, current = scores(det)
        if (
            m["qms"] != new["det_sha"]
            or old["pose_sha"] != new["pose_sha"]
            or not all(np.array_equal(a, b) for a, b in zip(ids, ids2, strict=True))
        ):
            raise ValueError("Different evaluation conditions")
        checked = binding(path / "runtime", det)
        if checked["qms"] != m["qms"]:
            raise ValueError("Binding mismatch")
        bindings.append(checked)
        diagnostic.append(
            {"before": ref, "after": det, **coverage.compare(current, base)}
        )
        for row in (old, new):
            row.update(sports(row["det"]))
            rows.append(row)
        for metric in before:
            diff = after[metric] - before[metric]
            if diff.shape != (DRAWS + 1,):
                raise ValueError("Incomplete pairing")
            lo, lo95, hi95, hi = np.quantile(diff[1:], [0.00625, 0.025, 0.975, 0.99375])
            deltas.append(
                {
                    "before": ref,
                    "after": det,
                    "metric": metric,
                    "difference": float(diff[0]),
                    "lo9875": float(lo),
                    "hi9875": float(hi),
                    "lo95": float(lo95),
                    "hi95": float(hi95),
                }
            )
            draws[ref + "_" + metric] = diff
            print(ref, deltas[-1], flush=True)
    save_table(DELIVER / "calibration-results.csv", rows)
    save_table(DELIVER / "calibration-differences.csv", deltas)
    save_table(DELIVER / "calibration-coverage.csv", diagnostic)
    save_table(
        RESULTS / "calibration-draws.csv",
        [
            {"index": i, **{k: float(v[i]) for k, v in draws.items()}}
            for i in range(DRAWS + 1)
        ],
    )
    return {
        "rows": rows,
        "effects": deltas,
        "coverage": diagnostic,
        "bindings": bindings,
        "draws": sha(RESULTS / "calibration-draws.csv"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    geometry()
    if args.geometry:
        return
    if args.partial:
        for det in ("compact", "balanced", *CONFIG):
            if (HERE / "scores" / (det + "-w6467") / "proof.json").is_file():
                entry = scores(det)[0]
                print(det, entry["person_AP"], entry["AP"], flush=True)
        return
    d = diagnostics()
    if args.diagnostic:
        print(d["replayed_bytes_identical"])
        return
    jobs = ledger()
    result = paired()
    write(RESULTS / "calibration.json", {"jobs": jobs, "diagnostics": d, **result})


if __name__ == "__main__":
    main()
