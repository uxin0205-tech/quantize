"""Join exact evaluation receipts. Summaries weight each seed combination equally."""

import argparse
from functools import lru_cache
from itertools import product
from statistics import mean, stdev

import design as d
import numpy as np
from design import WORK, read, sha, table

YOLO = {
    "PTQ": d.DETECTORS[:1],
    "Original": d.DETECTORS[1:4],
    "Reduced": d.DETECTORS[4:],
}
MODES = {
    "ptq": ("PTQ", "PTQ"),
    **{
        s + a: (label, mode)
        for s, label in d.SCOPES.items()
        for a, mode in d.ARMS.items()
    },
}
BOX = (
    "person_AP",
    "coco_ball_AP",
    "coco_bat_AP",
    "ball_AP",
    "bat_AP",
    "ball_F1",
    "bat_F1",
    "endpoints",
    "mlb_AP",
    "mlb_F1",
)
EXTRA = (
    "person_AP50",
    "person_AP75",
    "coco_ball_AP50",
    "coco_ball_AP75",
    "coco_bat_AP50",
    "coco_bat_AP75",
    "ball_AP50",
    "ball_AP75",
    "bat_AP50",
    "bat_AP75",
    "mlb_AP50",
    "mlb_AP75",
    "ball_P",
    "ball_R",
    "ball_TP",
    "ball_FP",
    "ball_FN",
    "bat_P",
    "bat_R",
    "bat_TP",
    "bat_FP",
    "bat_FN",
)
POSE = (
    "AP",
    "AP50",
    "AP75",
    "AP_M",
    "AP_L",
    "AR",
    "PCK_all",
    "wrists",
    "elbows",
    "arms",
)
THRESHOLDS = tuple(range(50, 100, 5))


def validate_models(names):
    protocol = read(WORK / "protocol.json")
    assert all(sha(d.CODE / k) == v for k, v in protocol["codes"].items())
    assert all(sha(d.plan.ENGINE / k) == v for k, v in protocol["engine"].items())
    assert protocol["source"] == d.model_record("ptq")
    assert protocol["scopes"] == d.SCOPES and protocol["arms"] == d.ARMS
    assert tuple(protocol["detectors"]) == d.DETECTORS
    models = {}
    training, history, pilots, changes = [], [], [], []
    fixed = read(d.plan.ORIGIN / "confirmation.json")
    for n in names:
        key = d.key(n)
        model = d.model_record(n)
        path = d.model_path(n)
        header = read(path / "index.json")
        assert header["region_policy"] == model["policy"] and model["key"] == key
        assert "_".join(model["policy"][z] for z in d.ZONES) == key
        assert (
            sha(path / "weights.bin")
            == header["payload_sha256"]
            == model["payload_sha256"]
        )
        for file, checksum in header["table_checksums"].items():
            assert sha(path / file) == checksum
        assert sum(x.stat().st_size for x in path.iterdir()) == model["model_bytes"]
        check = read(WORK / "confirmation" / (key + ".json"))
        assert all(check[k] == v for k, v in model.items())
        assert not check["saturations"] and check["joint_group"] == 4
        assert all(fixed[k] == v for k, v in check["data"].items())
        assert check["data"]["crops"] == 1654 and check["data"]["images"] == 586
        qms = read(WORK / "qms" / (n + ".json"))
        assert qms["raw"] == model and sha(WORK / "qms" / (n + ".qms")) == qms["sha256"]
        group = n if n == "ptq" else n[:-4]
        scope, arm = MODES[group]
        seed = d.TRAIN[n][2] if n != "ptq" else ""
        models[n] = {
            "pose": n,
            "group": group,
            "scope": scope,
            "method": arm,
            "pose_seed": seed,
            "gt_AP": check["scores"]["AP"],
            "gt_AP50": check["scores"]["AP .5"],
            "gt_AP75": check["scores"]["AP .75"],
            "pose_bytes": model["model_bytes"],
            "pose_qms_bytes": qms["qms_bytes"],
            "pose_payload": model["payload_sha256"],
            "pose_qms_sha256": qms["sha256"],
        }
        if n == "ptq":
            continue
        region, mode, s = d.TRAIN[n]
        r = read(WORK / "fits" / (n + ".json"))
        conf = r["recipe"]
        assert conf["name"] == n and conf["protocol"] == sha(WORK / "protocol.json")
        assert conf["scope"] == region and conf["arm"] == mode and conf["seed"] == s
        assert conf["source"] == d.KEY and conf["steps"] == 392
        assert all(
            conf[k] == protocol["seed_data"][str(s)][k]
            for k in ["fit", "check", "input"]
        )
        assert len(r["history"]) == 9
        trials = [read(WORK / "pilots" / f"{group}{i}.json") for i in range(3)]
        pick = min(range(3), key=lambda i: trials[i]["history"][-1]["objective"])
        assert trials[pick]["recipe"]["rates"] == conf["rates"]
        if s == d.SEEDS[0]:
            for j, trial in enumerate(trials):
                tp = trial["recipe"]
                assert tp["steps"] == 48 and tp["seed"] == s and tp["name"] == n
                assert trial["history"][0] == r["history"][0]
                pilots.append(
                    {
                        "group": group,
                        "scope": scope,
                        "method": arm,
                        "seed": s,
                        "trial": j + 1,
                        "weight_lr": tp["rates"][0],
                        "step_lr": tp["rates"][1],
                        "initial": trial["history"][0]["objective"],
                        "final": trial["history"][-1]["objective"],
                        "selected": int(j == pick),
                    }
                )
        for epoch, h in enumerate(r["history"]):
            history.append(
                {
                    "pose": n,
                    "group": group,
                    "scope": scope,
                    "method": arm,
                    "seed": s,
                    "epoch": epoch,
                    "updates": 49 * epoch,
                    **h,
                }
            )
        assert set(r["changes"]) == {d.ZONES[d.CODES.index(c)] for c in region}
        for z, m in model["policy"].items():
            if z not in r["changes"]:
                assert (
                    m == d.POLICY[z]
                    and model["bank_hashes"][m] == protocol["source"]["bank_hashes"][m]
                )
                continue
            folder = WORK / "bank" / m
            spec = read(folder / "spec.json")
            assert (
                spec["recipe"] == conf
                and spec["bits"] == d.BITS[z]
                and spec["regions"] == [z]
            )
            assert spec["sha256"] == model["bank_hashes"][m] == sha(folder / "ints.npz")
            origin = read(d.plan.ORIGIN / "bank" / d.POLICY[z] / "spec.json")
            assert spec["codebook"][z] == origin["codebook"][z]
            detail = read(folder / "diagnostics.json")
            row = r["changes"][z]
            assert len(detail) == row["matrices"]
            for k, v in row.items():
                if k != "matrices":
                    assert v == sum(x[k] for x in detail.values())
            changes.append({"pose": n, "zone": z, "bits": d.BITS[z], **row})
        totals = {
            k: sum(row[k] for row in r["changes"].values())
            for k in (
                "matrices",
                "groups",
                "count",
                "changed_codes",
                "changed_multipliers",
                "changed_values",
                "saturated_offset",
            )
        }
        if mode == "f":
            assert totals["changed_codes"] == 0 and conf["rates"][0] == 0
        elif mode == "w":
            assert totals["changed_multipliers"] == 0 and conf["rates"][1] == 0
        h0, h8 = r["history"][0], r["history"][8]
        training.append(
            {
                **models[n],
                "fit": conf["fit"],
                "check": conf["check"],
                "weight_lr": conf["rates"][0],
                "step_lr": conf["rates"][1],
                "updates": 392,
                **totals,
                "code_pct": 100 * totals["changed_codes"] / totals["count"],
                "multiplier_pct": 100
                * totals["changed_multipliers"]
                / totals["groups"],
                "value_pct": 100 * totals["changed_values"] / totals["count"],
                "initial_vector_nmse": h0["vector_nmse"],
                "final_vector_nmse": h8["vector_nmse"],
                "initial_cell_pct": 100 * h0["cell_change_fraction"],
                "final_cell_pct": 100 * h8["cell_change_fraction"],
            }
        )
    return models, {
        "training": training,
        "epochs": history,
        "pilots": pilots,
        "weight_changes": changes,
    }


def box_metrics(profile, raw, coco):
    assert raw["sha256"] == coco["file_sha256"] and coco["flip"] == "False"
    assert (
        coco["images"] == "5000"
        and float(coco["person_floor"]) == 0.25
        and float(coco["ball_bat_floor"]) == 0.001
    )
    assert float(raw["person_AP"]) == float(coco["person_AP"])
    sports = read(d.plan.SYS.parent / "sports" / (profile + ".json"))
    assert sports["qms"] == raw["sha256"] and sports["run"] == profile
    assert sports["bbat"]["images"] == 683 and sports["mlb"]["images"] == 408
    fields = {k: float(raw[k]) for k in BOX}
    for cutoff in ("AP50", "AP75"):
        fields["person_" + cutoff] = float(coco["person_" + cutoff])
        fields["mlb_" + cutoff] = 100 * sports["mlb"]["ball_ap"][cutoff]
    assert abs(fields["mlb_AP"] - 100 * sports["mlb"]["ball_ap"]["AP50_95"]) < 1e-7
    for obj in ("ball", "bat"):
        stats = sports["bbat"][obj]
        ap = sports["bbat"][obj + "_ap"]
        assert fields["coco_" + obj + "_AP"] == float(coco[obj + "_AP"])
        assert abs(fields[obj + "_AP"] - 100 * ap["AP50_95"]) < 1e-7
        assert abs(fields[obj + "_F1"] - 100 * stats["f1"]) < 1e-7
        for cutoff in ("AP50", "AP75"):
            fields["coco_" + obj + "_" + cutoff] = float(coco[obj + "_" + cutoff])
            fields[obj + "_" + cutoff] = 100 * ap[cutoff]
        fields.update(
            {
                obj + "_P": 100 * stats["precision"],
                obj + "_R": 100 * stats["recall"],
                obj + "_TP": stats["tp"],
                obj + "_FP": stats["pred"] - stats["tp"],
                obj + "_FN": stats["gt"] - stats["tp"],
            }
        )
    assert set(fields) == set(BOX + EXTRA)
    return fields


def detectors():
    rows = {r["run"]: r for r in d.rows(d.YOLO / "results.csv")}
    coco = {r["run"]: r for r in d.rows(d.YOLO / "coco_results.csv")}
    assert set(rows) == set(d.DETECTORS)
    data = {}
    ids = None
    for group, names in YOLO.items():
        for profile in names:
            raw = rows[profile]
            folder = WORK / profile
            sig = read(folder / "inputs.json")
            det = sig["detector"]
            assert (
                raw["sha256"]
                == det["sha256"]
                == sha(d.YOLO / "models" / det["weights"])
            )
            assert raw["evaluation"] == "no-flip" and raw["condition"] == det["phase"]
            assert (
                raw["condition"]
                == {"PTQ": "PTQ", "Original": "inherited", "Reduced": "reduced"}[group]
            )
            assert det["seed"] == raw["seed"]
            assert (
                sig["threshold"] == 0.25
                and sig["images"] == 5000
                and sig["annotations"] == d.proof()["annotations"]
            )
            assert sig["crops"]["boxes"] == sha(
                d.plan.SYS / "detections" / profile / "boxes.json"
            )
            assert float(raw["person_AP"]) == sig["person_AP"]
            data[profile] = {
                "detector": profile,
                "yolo": group,
                "yolo_seed": raw["seed"],
                "boxes": sig["crops"]["n"],
                "det_qms_bytes": int(raw["bytes"]),
                **box_metrics(profile, raw, coco[profile]),
                "detector_sha256": raw["sha256"],
            }
            if ids is None:
                ids = np.array(
                    sorted(
                        x["image_id"]
                        for x in d.rows(folder / "scores/ptq/s16-m04-images.csv")
                    ),
                    dtype=int,
                )
                ids.sort()
                assert len(set(ids)) == 5000
    return data, ids


def precision(tp, fp, gt):
    t = tp.cumsum(1)
    f = fp.cumsum(1)
    p = t / np.maximum(t + f, 1)
    p = np.maximum.accumulate(p[:, ::-1], axis=1)[:, ::-1]
    recall = t / gt
    ip = np.array([np.searchsorted(row, np.linspace(0, 1, 101)) for row in recall])
    values = np.take_along_axis(np.pad(p, ((0, 0), (0, 1))), ip, axis=1)
    ap = values.mean(1) * 100
    dense = (p * tp).sum(1) / gt * 100
    return t, p, recall, ip, values, ap, dense


def thresholds(path, ids, r):
    """Unroll the precision envelope. Only 101-point AP is official."""
    with np.load(path) as a:
        np.testing.assert_array_equal(a["image_ids"], ids)
        gt = int(a["gt"].sum())
        assert gt == 6352
        tp, fp = a["tp"], a["fp"]
    t, p, recall, ip, values, ap, dense = precision(tp, fp, gt)
    np.testing.assert_allclose(
        [ap.mean(), ap[0], ap[5]], [r["AP"], r["AP50"], r["AP75"]], atol=1e-7, rtol=0
    )
    return [
        {
            "OKS": threshold / 100,
            "AP": ap[i],
            "matched": int(t[i, -1]),
            "GT": gt,
            "max_recall": recall[i, -1] * 100,
            "recall_points": int((ip[i] < p.shape[1]).sum()),
            "contribution_81": float(values[i, 81] * (100 / 101)),
            "contribution_90": float(values[i, 90] * (100 / 101)),
            "envelope_AP": dense[i],
        }
        for i, threshold in enumerate(THRESHOLDS)
    ]


@lru_cache(1)
def parent_output(folder):
    with np.load(folder / "ptq.npz") as f:
        return dict(f)


def shift(folder, n, boxes):
    """Compare decoded poses on identical inputs, before OKS NMS."""
    parent = parent_output(folder)
    with np.load(folder / (n + ".npz")) as f:
        x = dict(f)
    assert x["xy"].shape == (boxes, 17, 2)
    assert x["selected"].shape == x["score"].shape == (boxes, 17)
    assert (
        x["xy"].dtype == x["score"].dtype == np.int16 and x["selected"].dtype == np.int8
    )
    diff = (x["xy"].astype(np.float64) - parent["xy"]) / 128
    distance = np.hypot(diff[..., 0], diff[..., 1])
    return {
        "cell_change_pct": 100 * np.mean(x["selected"] != parent["selected"]),
        "score_change_pct": 100 * np.mean(x["score"] != parent["score"]),
        "xy_change_pct": 100 * np.mean(distance != 0),
        "crop_shift_mean": float(distance.mean()),
        "crop_shift_p95": float(np.quantile(distance, 0.95)),
    }


def pair(det, model, ids):
    profile, n = det["detector"], model["pose"]
    base = WORK / profile
    folder = base / "scores" / n
    rec = read(base / "results" / (n + ".json"))
    assert rec["profile"] == profile and rec["name"] == n
    r, audit = rec["result"], rec["audit"]
    assert (
        r["images"] == rec["images"] == 5000
        and r["boxes"] == det["boxes"] == rec["boxes"]
    )
    assert r["box_threshold"] == 0.25 and audit["model"] == d.model_record(n)
    assert all(r[k] == audit[k] for k in ("AP", "AP50", "AP75", "after_nms"))
    assert sum(x[1] for x in audit["scans"]) == 847872 * r["boxes"] and not any(
        x[0] for x in audit["scans"]
    )
    log = read(base / "raw" / (n + ".json"))
    assert log["spec"]["model"] == audit["model"] and log["scans"] == audit["scans"]
    assert sha(base / "inputs.json") == rec["inputs_sha256"] == log["spec"]["input"]
    assert sha(base / "raw" / (n + ".npz")) == log["outputs"] == audit["raw_sha256"]
    assert sha(folder / "outputs.npz") == audit["outputs_sha256"]
    matches = folder / "s16-m04-matches.npz"
    assert sha(matches) == audit["matches_sha256"]
    assert sha(folder / "s16-m04-scores.json") == audit["receipt_sha256"]
    assert rec["samples"] == f"{n}-{audit['matches_sha256']}-1213-10000.npy"
    sample = base / "auxiliary" / rec["samples"]
    assert sha(sample) == rec["samples_sha256"]
    boot = np.load(sample)
    assert boot.shape == (10000,) and np.all(np.isfinite(boot))
    curve = thresholds(matches, ids, r)
    joints = d.rows(folder / "s16-m04-joints.csv")
    assert len(joints) == 21 and int(joints[-4]["labelled"]) == 68215
    assert sum(int(row["labelled"]) for row in joints[:17]) == 68215
    assert all(abs(float(j["PCK_all"]) - r[j["joint"]]) < 1e-7 for j in joints[-4:])
    values = {k: r["all" if k == "PCK_all" else k] for k in POSE}
    row = {
        **det,
        **model,
        **values,
        **shift(base / "raw", n, r["boxes"]),
        "joint_hits": int(joints[-4]["hits"]),
        "arms_hit": int(joints[-1]["hits"]),
        "images": r["images"],
        "after_nms": r["after_nms"],
        **{
            k: r[k]
            for k in ("TP", "FP", "FN", "P", "R", "F1", "AR50", "AR75", "AR_M", "AR_L")
        },
        "pair_qms_bytes": model["pose_qms_bytes"] + det["det_qms_bytes"],
        "envelope_AP": mean(x["envelope_AP"] for x in curve),
        "AP75_recall": curve[5]["max_recall"],
        "AP75_matched": curve[5]["matched"],
        "AP75_grid": curve[5]["recall_points"],
        "AP75_at_81": curve[5]["contribution_81"],
        "AP50_recall": curve[0]["max_recall"],
        "AP50_matched": curve[0]["matched"],
        "AP50_grid": curve[0]["recall_points"],
        "AP50_at_90": curve[0]["contribution_90"],
    }
    identity = {"detector": profile, "pose": n}
    provenance = {
        **identity,
        **{k: v for k, v in audit.items() if k.endswith("_sha256")},
        "inputs_sha256": rec["inputs_sha256"],
        "samples_sha256": rec["samples_sha256"],
    }
    return (
        row,
        boot,
        [{**identity, **q} for q in curve],
        [{**identity, **j} for j in joints],
        provenance,
    )


def ci(name, v, alpha=0.05):
    low, high = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    return {name + "_low": float(low), name + "_high": float(high)}


def avg(rows, k):
    return float(np.mean([float(x[k]) for x in rows]))


def aggregate(records, draws, groups):
    base = d.DETECTORS[0]
    ref = records[base, "ptq"]
    ref_sample = draws[base, "ptq"]
    summary = []
    details = []
    for y, profiles in YOLO.items():
        for g, names in groups.items():
            idx = list(product(profiles, names))
            meta = {"yolo": y, "group": g, "scope": MODES[g][0], "method": MODES[g][1]}
            for p, n in idx:
                raw = records[p, n]
                m = records[p, "ptq"]
                y0 = records[base, n]
                delta = raw["AP"] - ref["AP"]
                core = {
                    **meta,
                    "detector": p,
                    "pose": n,
                    "yolo_seed": raw["yolo_seed"],
                    "pose_seed": raw["pose_seed"],
                    **{k: raw[k] for k in POSE[:3]},
                    "delta": delta,
                    "pose_effect": raw["AP"] - m["AP"],
                    "pose_joint_hits": raw["joint_hits"] - m["joint_hits"],
                    "pose_arms_hit": raw["arms_hit"] - m["arms_hit"],
                    "yolo_effect": raw["AP"] - y0["AP"],
                    "interaction": raw["AP"] - m["AP"] - y0["AP"] + ref["AP"],
                    **{
                        "delta_" + k: raw[k] - ref[k]
                        for k in (
                            "AP50",
                            "AP75",
                            "wrists",
                            "elbows",
                            "envelope_AP",
                            "AP75_at_81",
                            "AP50_at_90",
                        )
                    },
                    **ci("delta", draws[p, n] - ref_sample),
                }
                details.append({**core, **raw})
            rows = details[-len(idx) :]
            held = [
                r
                for r in rows
                if str(d.SEEDS[0]) not in (str(r["pose_seed"]), str(r["yolo_seed"]))
            ]
            assert len(held) == (1 if len(names) == 1 else 2) * (
                1 if len(profiles) == 1 else 2
            )
            means = np.mean([draws[p, n] for p, n in idx], axis=0)
            y_only = np.mean([draws[p, "ptq"] for p in profiles], axis=0)
            m_only = np.mean([draws[base, n] for n in names], axis=0)
            ap = [r["AP"] for r in rows]
            stats = {
                **meta,
                "n": len(rows),
                **{k: avg(rows, k) for k in POSE[:3]},
                "delta": avg(rows, "delta"),
                **ci("delta", means - ref_sample),
                "bootstrap_delta_mean": float(np.mean(means - ref_sample)),
                "bootstrap_delta_median": float(np.median(means - ref_sample)),
                "min": min(ap),
                "max": max(ap),
                "sd": stdev(ap) if len(ap) > 1 else "",
                "wins": sum(v > ref["AP"] for v in ap),
                "pose_wins": sum(r["pose_effect"] > 0 for r in rows),
                "yolo_wins": sum(r["yolo_effect"] > 0 for r in rows),
                "nonpilot_n": len(held),
                "nonpilot_AP": avg(held, "AP"),
                "nonpilot_delta": avg(held, "delta"),
                "nonpilot_wins": sum(r["delta"] > 0 for r in held),
                "pose_effect": avg(rows, "pose_effect"),
                **ci("pose", means - y_only),
                "yolo_effect": avg(rows, "yolo_effect"),
                **ci("yolo", means - m_only),
                "interaction": avg(rows, "interaction"),
                **ci("interaction", means - y_only - m_only + ref_sample),
                **{
                    k: avg(rows, k)
                    for k in (
                        "delta_AP50",
                        "delta_AP75",
                        "delta_wrists",
                        "delta_elbows",
                        "joint_hits",
                        "arms_hit",
                        "pose_joint_hits",
                        "pose_arms_hit",
                        "cell_change_pct",
                        "score_change_pct",
                        "xy_change_pct",
                        "crop_shift_mean",
                        "crop_shift_p95",
                        *POSE[3:],
                        "gt_AP",
                        "gt_AP50",
                        "gt_AP75",
                        "envelope_AP",
                        "delta_envelope_AP",
                        "AP75_matched",
                        "AP75_grid",
                        "AP75_recall",
                        "AP75_at_81",
                        "delta_AP75_at_81",
                        "AP50_recall",
                        "AP50_matched",
                        "AP50_grid",
                        "AP50_at_90",
                        "delta_AP50_at_90",
                        *BOX,
                        *EXTRA,
                        "boxes",
                        "pose_qms_bytes",
                        "det_qms_bytes",
                        "pair_qms_bytes",
                    )
                },
            }
            # Keep the 18 prespecified MambaPose contrasts as a separate family.
            stats.update(
                ci("family", means - ref_sample, 0.05 / 18)
                if y == "PTQ" and g != "ptq"
                else {"family_low": "", "family_high": ""}
            )
            assert (
                abs(
                    stats["delta"]
                    - stats["pose_effect"]
                    - stats["yolo_effect"]
                    + stats["interaction"]
                )
                < 1e-8
            )
            summary.append(stats)
    assert len(details) == len(records) and len(summary) == len(YOLO) * len(groups)
    assert len({(r["detector"], r["pose"]) for r in details}) == len(details)
    return details, summary


def collect(scopes, preview):
    out = WORK / "preview" if preview else d.DEST
    names = ["ptq", *[n for s in scopes for n in d.cases(s)]]
    assert len(set(names)) == len(names)
    if not preview:
        assert tuple(names) == d.RUNS
    models, audits = validate_models(names)
    dets, ids = detectors()
    groups = {g: [k for k, m in models.items() if m["group"] == g] for g in MODES}
    groups = {g: ks for g, ks in groups.items() if ks}
    assert all(len(v) == (1 if k == "ptq" else 3) for k, v in groups.items())
    records, draws = {}, {}
    curves, joints, provenance = [], [], []
    for p, n in product(dets, names):
        row, vals, curve, joint, log = pair(dets[p], models[n], ids)
        records[p, n] = row
        draws[p, n] = vals
        curves.extend(curve)
        joints.extend(joint)
        provenance.append(log)
    details, summary = aggregate(records, draws, groups)
    audits.update(
        models=list(models.values()),
        detectors=list(dets.values()),
        thresholds=curves,
        joints=joints,
        receipts=provenance,
    )
    for k, rs in audits.items():
        if rs:
            table(out / "audit" / (k + ".csv"), rs)
    table(out / "results.csv", details)
    table(out / "summary.csv", summary)
    table(out / "pose.csv", [r for r in summary if r["yolo"] == "PTQ"])
    table(out / "detector.csv", [r for r in summary if r["group"] == "ptq"])
    print(len(names), "models,", len(details), "pairs,", len(summary), "group means")
    for r in summary:
        if r["yolo"] == "PTQ" or r["group"] == "ptq":
            print(
                r["yolo"],
                r["group"],
                *(
                    round(r[k], 4)
                    for k in (
                        "AP",
                        "AP50",
                        "AP75",
                        "delta",
                        "delta_low",
                        "delta_high",
                        "gt_AP",
                        "delta_envelope_AP",
                    )
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", nargs="*", choices=tuple(d.SCOPES))
    args = parser.parse_args()
    assert __debug__
    collect(
        tuple(d.SCOPES) if args.preview is None else args.preview,
        args.preview is not None,
    )
