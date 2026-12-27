"""Replay the APs and corrected intervals for the local report without launching a GPU."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from final06 import coordinate_plan as coord
from final06 import extension_pose as transfer
from final06 import site_plan as site
from final06.protocol import ROOT, read, sha, write
from final06.system_catalog import rows, write_csv
from final06.system_eval import BASE, HERE, lock, scoring
from final06.system_stats import pack
from research06 import cross, rom_read
from research06.shared import OUT

DEST = OUT / "audit"
MAIN = OUT / "04-main"
ROI = OUT / "03-crop"
DEPLOY = OUT / "delta-coco"
REPLAY = ROOT / "deploy/06-delta/rom"
SEEDS = coord.SEEDS


def require(condition, name):
    if not condition:
        raise ValueError(name)


def rom():
    layout = read(REPLAY / "layout.json")
    total = original = count = 0
    for k in ("s16", "m04"):
        desc = layout[k]
        buf = (REPLAY / f"{k}-delta.bin").read_bytes()
        rom_read.verify(buf, desc)
        r = read(OUT / "02-lut" / (k + "-deployment.json"))
        require(desc["sha256"] == r["rom"] and len(buf) == r["bytes"], k)
        total += len(buf)
        original += desc["raw_bytes"]
        count += len(desc["tables"])
    require((total, original, count) == (145443, 212418, 25), "ROM")
    return {"original": original, "compressed": total, "tables": count}


def main():
    q = read(MAIN / "queue.json")
    checks = defaultdict(list)
    for job in q["jobs"]:
        if job["status"] in ("done", "reused"):
            require(all((ROOT / p).is_file() for p in job["outputs"]), job["id"])
            checks["main"].append(job["id"])
    require(sha(OUT / "plan.json") == read(MAIN / "handoff.json")["plan"], "main plan")
    require(
        all(sha(ROOT / k) == v for k, v in read(OUT / "plan.json")["hashes"].items()),
        "code",
    )
    require(lock() == read(HERE / "sources.json"), "frozen system")
    coord.validate()
    weighted = scoring()[1].weighted_ap
    ap, draws, common, receipts, contrasts = {}, {}, {}, [], []

    def one(name, cache=None):
        if name not in ap:
            data, _, point, digest = pack(name, weighted)
            for k in ("image_ids", "gt"):
                np.testing.assert_array_equal(common.setdefault(k, data[k]), data[k])
            path = HERE / "scores" / name
            pf = HERE / "reference.json" if name == "reference" else path / "proof.json"
            p = read(pf)
            if name != "reference":
                require(
                    p["with_fp_opcode"] == 0
                    and p["batch"] == 1
                    and p["joint_group"] == 4,
                    name,
                )
                if (path / "machine.json").exists():
                    require(
                        p["machine"] == sha(path / "machine.json"), name + " kernels"
                    )
            receipts.append(
                [
                    name,
                    p["scores"]["images"],
                    p["scores"]["boxes"],
                    *point,
                    sha(pf),
                    digest,
                ]
            )
            ap[name] = point[0]
        if cache is None:
            return ap[name]
        if name not in draws:
            digest = sha(HERE / "scores" / name / (BASE + "-matches.npz"))
            blob = cache / "draws" / f"{name}-{digest}-1213-10000.npy"
            z = np.load(blob, allow_pickle=False)
            require(z.shape == (10000, 2) and np.isfinite(z).all(), blob.name)
            # Re-evaluate one common image draw from scratch against the original matches.
            rng = np.random.default_rng(1213)
            w = np.bincount(rng.integers(0, 5000, 5000), minlength=5000)
            with np.load(
                HERE / "scores" / name / (BASE + "-matches.npz"), allow_pickle=False
            ) as f:
                require(
                    abs(weighted(dict(f), w) - z[0, 0]) < 1e-8, name + " paired sample"
                )
            draws[name] = np.r_[ap[name], z[:, 0]]
        return draws[name]

    def two(family, label, delta, reference, coverage):
        require(delta.shape == (3, 10001), family)
        d = delta.mean(0)
        alpha = (1 - coverage) / 2
        lo, hi = np.quantile(d[1:], [alpha, 1 - alpha])
        np.testing.assert_allclose(
            [*delta[:, 0], d[0], lo, hi], reference, atol=1e-9, rtol=0
        )
        contrasts.append(
            [family, label, *delta[:, 0], d[0], round(coverage * 100, 4), lo, hi]
        )

    catalog = list(rows(ROOT / "research06/data/system-baseball.csv"))
    require(len(catalog) == len({r["組合 ID"] for r in catalog}) == 69, "catalog")
    for r in catalog:
        name = r["組合 ID"]
        require(
            abs(one(name) - float(r["Pose AP"])) < 1e-9
            and sha(HERE / "scores" / name / (BASE + "-matches.npz"))
            == r["配對檔 SHA256"],
            name,
        )
    one("reference-w8")
    path = OUT / "deployment-path"
    recipe = read(path / "plan.json")
    receipt = read(path / "checked.json")
    require(
        receipt["plan"] == sha(path / "plan.json")
        and receipt["scores"] == sha(path / "scores.csv")
        and recipe["script"] == sha(ROOT / "deployment_path.py"),
        "deployment path",
    )
    for rec in rows(path / "scores.csv"):
        delta = one(rec["A"], path) - one(rec["B"], path)
        np.testing.assert_allclose(
            [delta[0], *np.quantile(delta[1:], [0.025 / 6, 1 - 0.025 / 6])],
            [float(rec[k]) for k in ("delta", "lower", "upper")],
            rtol=0,
            atol=1e-10,
        )
        checks["path"].append(rec["comparison"])
    roi = {r["detector"]: float(r["pose_AP"]) for r in rows(ROI / "scores.csv")}
    for detector, v in roi.items():
        require(one(detector + "-w6467") == v, detector)

    def yr(tag):
        return np.stack(
            [
                one(
                    ("compact" if tag == "compact" else f"roi{s}{tag[0]}") + "-w6467",
                    ROI,
                )
                for s in SEEDS
            ]
        )

    for name, rec in read(ROI / "effects.json").items():
        two(
            "YOLO",
            "crop-" + name,
            yr("crop") - yr(name),
            [*rec["per_seed"], rec["delta"], *rec["ci"]],
            rec["coverage"],
        )

    def mr(arm, det="compact"):
        values = []
        for seed in SEEDS:
            name = det + "-" + coord.label(seed, arm)
            cache = site.SITE if arm in coord.CONTROLS else coord.OUT
            if det == "balanced":
                transfer.proof(det, seed, arm)
                cache = site.PREVIOUS if name == "balanced-vector" else transfer.OUT
            values.append(one(name, cache))
        return np.stack(values)

    for rec in rows(coord.OUT / "scores.csv"):
        if rec["AP"]:
            name = "compact-" + rec["id"]
            p = read(HERE / "scores" / name / "proof.json")
            require(
                one(name) == float(rec["AP"])
                and p["matches"] == rec["matches"]
                and p["qms"] == rec["qms"],
                name,
            )
    for arm in coord.ARMS:
        file = coord.OUT / "effects" / (arm + ".json")
        if file.exists():
            effect = read(file)
            require(effect["plan"] == sha(coord.OUT / "plan.json"), arm)
            ref = effect["contrasts"]["vector"]
            two(
                "MambaPose",
                arm,
                mr(arm) - mr("vector"),
                [*ref["seeds"], ref["AP"]["difference"], *ref["adjusted"]],
                0.99375,
            )
    for line in read(transfer.OUT / "transfer.json")["comparisons"]:
        arm, det = line[:2]
        if det == "balanced":
            two(
                "transfer",
                arm,
                mr(arm, det) - mr("vector", det),
                line[2:6] + line[7:],
                0.975,
            )
    if (cross.OUT / "effects.json").exists():
        require(cross.plan() == read(cross.OUT / "plan.json"), "cross plan")
        e = read(cross.OUT / "effects.json")
        require(
            e["scores"] == sha(cross.OUT / "scores.csv")
            and e["plan"] == sha(cross.OUT / "plan.json"),
            "cross evidence",
        )
        trials = []
        for t in cross.TRIALS.values():
            cross.proof(*t)
            trials.append(one(cross.folder(*t).name, cross.OUT))
        a, b, c, d = np.stack(trials).reshape(3, 4, 10001).transpose(1, 0, 2)
        for label, delta in {
            "combined": d - a,
            "detector": ((c - a) + (d - b)) / 2,
            "pose": ((b - a) + (d - c)) / 2,
            "interaction": (d - c) - (b - a),
        }.items():
            est = e["contrasts"][label]
            two(
                "cross", label, delta, [*est["seeds"], est["delta"], *est["ci"]], 0.9875
            )
    if (DEPLOY / "verified.json").exists():
        c = read(DEPLOY / "verified.json")
        require(
            c["plan"] == sha(DEPLOY / "plan.json")
            and c["code"] == sha(ROOT / "research06/delta_eval.py")
            and c["joints"] == 180863
            and c["fp_opcodes"] == [0, 0]
            and c["scores"]
            == read(HERE / "scores/balanced-w6467/proof.json")["scores"],
            "delta",
        )
        for folder, digest in zip(
            ("detections/balanced", "crops/balanced", "scores/balanced-w6467"),
            c["proofs"],
            strict=True,
        ):
            require(sha(DEPLOY / folder / "proof.json") == digest, folder)
        checks["delta"].append("verified")
    if (OUT / "followup/queue.json").exists():
        f = read(OUT / "followup/queue.json")
        require(
            f["plan"] == sha(OUT / "followup/plan.json")
            and f["main"] == sha(MAIN / "queue.json"),
            "followup",
        )
        for job in f["jobs"]:
            if job["status"] == "done":
                require(sha(ROOT / job["output"]) == job["sha256"], job["id"])
                checks["additional"].append(job["id"])
    from projection_study import CONTROLS, EXTRA, TRIALS, check_features
    from projection_study import OUT as test

    fold = OUT / "crop-folds"
    train = read(fold / "complete.json")
    require(
        read(fold / "plan.json")["script"] == sha(ROOT / "check_crop.py")
        and train["plan"] == sha(fold / "plan.json")
        and all(
            sha(fold / k) == train[k]
            for k in ("folds.csv", "scores.csv", "integer_heads.npz")
        ),
        "holdout",
    )
    if (test / "effects.json").is_file():
        check_features()
        project = read(test / "effects.json")
        require(
            project["scores"] == sha(test / "scores.csv")
            and project["boxes"] == sha(test / "boxes.json")
            and project["plan"] == sha(test / "plan.json"),
            "projection receipts",
        )
        files = read(test / "boxes.json")["digests"]
        scores = list(rows(test / "scores.csv"))
        require([r["id"] for r in scores] == TRIALS, "projection IDs")
        for r in scores:
            tag = r["id"]
            root = ROI if tag in CONTROLS else test
            boxes = (
                HERE / "detections" / tag / "boxes.json"
                if tag in CONTROLS
                else test / "boxes" / (tag + ".json")
            )
            folder = root / "person" / tag
            info = read(folder / (BASE + "-scores.json"))
            f = folder / (BASE + "-matches.npz")
            require(
                sha(f) == info["matches_sha"]
                and sha(boxes) == files[tag] == info["source_sha"]
                and info["result"]["images"] == 5000
                and info["result"]["box_threshold"] == 0.25
                and float(r["AP"]) == info["result"]["AP"],
                tag,
            )
            with np.load(f, allow_pickle=False) as z:
                require(abs(weighted(dict(z)) - float(r["AP"])) < 1e-7, tag)
            if tag in EXTRA:
                checks["projection"].append(tag)
        for key, contrast in project["contrasts"].items():

            def get(tag, s):
                label = (
                    "compact"
                    if tag == "compact"
                    else (f"roi{s}c" if tag == "both" else tag + str(s))
                )
                root = ROI if label in CONTROLS else test
                digest = sha(root / "person" / label / (BASE + "-matches.npz"))
                point = next(float(r["AP"]) for r in scores if r["id"] == label)
                return np.r_[
                    point,
                    np.load(test / f"draws-{label}-{digest}.npy", allow_pickle=False),
                ]

            a, b = key.split("-")
            delta = np.stack([get(a, s) - get(b, s) for s in SEEDS])
            avg = delta.mean(0)
            np.testing.assert_allclose(
                [*delta[:, 0], avg[0], *np.quantile(avg[1:], [0.005, 0.995])],
                [*contrast["seeds"], contrast["delta"], *contrast["ci"]],
                rtol=0,
                atol=1e-10,
            )
    DEST.mkdir(exist_ok=True)
    write_csv(
        DEST / "AP.csv",
        ["id", "images", "boxes", "Pose_AP", "F1", "proof", "matches"],
        receipts,
    )
    write_csv(
        DEST / "effects.csv",
        ["family", "comparison", *SEEDS, "mean", "coverage_pct", "low", "high"],
        contrasts,
    )
    record = {
        "source": sha(HERE / "sources.json"),
        "main": len(checks["main"]),
        "followup": len(checks["additional"]),
        "rom": rom(),
        "delta": bool(checks["delta"]),
        "unique_pose_evaluations": len(ap),
        "draw_sets": len(draws),
        "pose_contrasts": len(contrasts),
        "deployment_contrasts": len(checks["path"]),
        "extra_bbox": len(checks["projection"]),
        "script": sha(Path(__file__)),
        "AP": sha(DEST / "AP.csv"),
        "effects": sha(DEST / "effects.csv"),
    }
    write(DEST / "checks.json", record, mutable=True)
    print({k: v for k, v in record.items() if len(str(v)) < 64})


if __name__ == "__main__":
    main()
