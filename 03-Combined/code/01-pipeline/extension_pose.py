"""Fixed three-seed transfer of two coordinate losses, plus crowding diagnostics."""

import argparse
from statistics import mean

import numpy as np

from . import coordinate_plan as coord
from . import site_plan as site
from .ablation_analysis import DRAWS, SEED, resample
from .coordinate_plan import ARMS, CONTROLS, SEEDS, label
from .extension_ball import OUT
from .protocol import read, sha, write
from .system_catalog import rows, write_csv
from .system_eval import HERE, scoring
from .system_stats import pack

TRANSFER = ("vector", "xy", "oks")
DETS = {"compact": 10750, "balanced": 10639}


def proof(det, seed, arm):
    model = label(seed, arm)
    p = read(HERE / "scores" / f"{det}-{model}" / "proof.json")
    ref = read(coord.score_dir(seed, arm) / "proof.json")
    s = p["scores"]
    if (
        (p["s16"], p["m04"], p["batch"], p["joint_group"], p["with_fp_opcode"])
        != (det, model, 1, 4, 0)
        or (s["images"], s["boxes"], s["box_threshold"]) != (5000, DETS[det], 0.25)
        or p["inputs"] != sha(HERE / "crops" / det / "proof.json")
        or p["source"] != sha(HERE / "sources.json")
        or p["qms"] != ref["qms"]
        or p["manifest"] != ref["manifest"]
    ):
        raise ValueError(("Inconsistent scoring inputs", det, model))
    return p


def score(seed, arm):
    from . import coordinate_train, site_train
    from .system_pose import run

    coord.validate()
    if arm not in TRANSFER or (seed, arm) == (1221, "vector"):
        raise ValueError("Do not rerun an existing control")
    study, trainer = (
        (site, site_train) if arm == "vector" else (coord, coordinate_train)
    )
    spec = trainer.verified(seed, arm)
    if spec["qms"] != proof("compact", seed, arm)["qms"]:
        raise ValueError("Transfer requires the same weights")
    run("balanced", label(seed, arm), bundle=study.folder(seed, arm))
    proof("balanced", seed, arm)


def stratify(det, seed, arm, weighted):
    name = det + "-" + label(seed, arm)
    pf = proof(det, seed, arm)
    data, counts, _, _ = pack(name, weighted)
    per_image = list(rows(HERE / "scores" / name / "s16-m04-images.csv"))
    values = np.array(
        [
            [
                int(r[c])
                for c in ("image_id", "GT", "TP", "FP", "arms_labelled", "arms_hit")
            ]
            for r in per_image
        ]
    ).T
    ids, gt, tp, fp, labelled, hit = values
    np.testing.assert_array_equal(ids, data["image_ids"])
    np.testing.assert_array_equal(gt, data["gt"])
    np.testing.assert_array_equal(values[2:4], counts)
    np.testing.assert_allclose(
        100 * hit.sum() / labelled.sum(), pf["scores"]["arms"], rtol=0, atol=1e-9
    )
    for group, mask, total in (
        ("0", gt == 0, 2654),
        ("1", gt == 1, 1098),
        ("2–4", (gt >= 2) & (gt <= 4), 850),
        ("5+", gt >= 5, 398),
    ):
        if int(mask.sum()) != total:
            raise ValueError("Changed number of annotated images")
        n = int(labelled[mask].sum())
        yield [
            det,
            arm,
            seed,
            group,
            total,
            int(gt[mask].sum()),
            int(fp[mask].sum()),
            int((gt - tp)[mask].sum()),
            n,
            int(hit[mask].sum()),
            100 * int(hit[mask].sum()) / n if n else None,
            weighted(data, mask.astype(np.int64)) if group != "0" else None,
        ]


def crowds(baseline=False):
    weighted = scoring()[1].weighted_ap
    roster = {"compact": list(CONTROLS)}
    if not baseline:
        roster["compact"].extend(ARMS)
        roster["balanced"] = TRANSFER
    out = [
        v
        for det, arms in roster.items()
        for arm in arms
        for seed in SEEDS
        for v in stratify(det, seed, arm, weighted)
    ]
    stem = "prior" if baseline else "crowds"
    write_csv(
        OUT / (stem + ".csv"),
        [
            "YOLO",
            "方法",
            "種子",
            "標註人數",
            "圖片",
            "人次",
            "FP",
            "FN",
            "標註手臂關節",
            "命中",
            "手臂 PCK",
            "分層 AP",
        ],
        out,
    )
    ix = {tuple(r[:4]): r for r in out}
    deltas = []
    for det, arms in roster.items():
        for arm in arms:
            if arm == "vector":
                continue
            for group in ("0", "1", "2–4", "5+"):

                def change(k, det=det, arm=arm, group=group):
                    return mean(
                        ix[det, arm, s, group][k] - ix[det, "vector", s, group][k]
                        for s in SEEDS
                    )

                deltas.append(
                    [
                        det,
                        arm,
                        group,
                        change(6),
                        change(7),
                        change(10) if group != "0" else None,
                        change(11) if group != "0" else None,
                    ]
                )
    write_csv(
        OUT / (stem + "-effects.csv"),
        ["YOLO", "方法", "標註人數", "FP 差", "FN 差", "手臂 PCK 差", "分層 AP 差"],
        deltas,
    )


def contrasts():
    coord.validate()
    shared, estimates, evidence = {}, {}, []
    weighted = scoring()[1].weighted_ap
    for det in DETS:
        for arm in TRANSFER:
            samples = []
            for seed in SEEDS:
                name = det + "-" + label(seed, arm)
                p = proof(det, seed, arm)
                cache = OUT
                if det == "compact":
                    cache = site.SITE if arm == "vector" else coord.OUT
                elif name == "balanced-vector":
                    cache = site.PREVIOUS
                ids, gt, obs, digest = resample(
                    name, weighted, cache_dir=cache / "draws"
                )
                for k, value in (("ids", ids), ("gt", gt)):
                    np.testing.assert_array_equal(shared.setdefault(k, value), value)
                if p["matches"] != digest or p["scores"]["AP"] != obs[0, 0]:
                    raise ValueError("Could not replay " + name)
                samples.append(obs[:, 0])
                evidence.append(
                    [
                        det,
                        arm,
                        seed,
                        name,
                        p["scores"]["AP"],
                        p["scores"]["AP75"],
                        p["scores"]["wrists"],
                        p["qms"],
                        digest,
                    ]
                )
            estimates[det, arm] = np.stack(samples)
    results = []
    for arm in TRANSFER[1:]:
        differences = {
            det: estimates[det, arm] - estimates[det, "vector"] for det in DETS
        }
        differences["balanced − compact"] = (
            differences["balanced"] - differences["compact"]
        )
        for det, diff in differences.items():
            v = diff.mean(axis=0)
            # Two preselected balanced comparisons control familywise alpha at .05.
            alpha = 0.025 if det == "balanced" else 0.05
            lo, hi = np.quantile(v[1:], [alpha / 2, 1 - alpha / 2])
            results.append(
                [
                    arm,
                    det,
                    *diff[:, 0].tolist(),
                    float(v[0]),
                    100 * (1 - alpha),
                    float(lo),
                    float(hi),
                ]
            )
        original = read(coord.OUT / "effects" / (arm + ".json"))["contrasts"]["vector"]
        np.testing.assert_allclose(
            differences["compact"][:, 0], original["seeds"], rtol=0, atol=1e-9
        )
    write_csv(
        OUT / "transfer-scores.csv",
        [
            "YOLO",
            "方法",
            "種子",
            "ID",
            "AP",
            "AP75",
            "手腕 PCK",
            "QMS SHA256",
            "配對 SHA256",
        ],
        evidence,
    )
    write_csv(
        OUT / "transfer.csv",
        [
            "方法",
            "YOLO",
            "1221",
            "1222",
            "1223",
            "平均 AP 差",
            "區間 %",
            "下限",
            "上限",
        ],
        results,
    )
    write(
        OUT / "transfer.json",
        {
            "resampling_seed": SEED,
            "draws": DRAWS,
            "comparisons": results,
            "plan": sha(OUT / "plan.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("score", "compare", "crowds", "prior"))
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("arm", choices=TRANSFER, nargs="?")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "score":
        score(args.seed, args.arm)
    elif args.action == "compare":
        contrasts()
    else:
        crowds(args.action == "prior")
