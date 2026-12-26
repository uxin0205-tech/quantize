"""Paired 2x2 follow-up with fixed training seeds and no new fitting."""

import argparse
import os
from itertools import product
from pathlib import Path

import numpy as np

from final06 import coordinate_plan as coord
from final06 import site_plan
from final06.ablation_analysis import DRAWS, SEED, resample
from final06.protocol import read, sha, write
from final06.system_catalog import write_csv
from final06.system_eval import HERE, scoring

from . import yolo
from .shared import OUT as REVIEW

OUT = REVIEW / "cross"
SEEDS = coord.SEEDS
CELLS = tuple(product(("equal", "crop"), ("vector", "xy")))
TRIALS = {f"{s}-{a}-{b}": (s, a, b) for s in SEEDS for a, b in CELLS}
CONTRASTS = {
    "combined": (-1, 0, 0, 1),
    "detector": (-0.5, -0.5, 0.5, 0.5),
    "pose": (-0.5, 0.5, -0.5, 0.5),
    "interaction": (1, -1, -1, 1),
}


def folder(s, a, b):
    return HERE / "scores" / (yolo.name(s, a) + "-" + coord.label(s, b))


def plan():
    if tuple(yolo.SEEDS) != tuple(SEEDS) or len(TRIALS) != 12 or DRAWS != 10000:
        raise ValueError("Changed factorial design")
    return {
        "review": sha(REVIEW / "plan.json"),
        "coordinate": sha(coord.OUT / "plan.json"),
        "code": sha(Path(__file__)),
        "source": sha(HERE / "sources.json"),
        "cells": [list(c) for c in CELLS],
        "profiles": [folder(*t).name for t in TRIALS.values()],
        "seeds": list(SEEDS),
        "statistic": "mean within-seed change of full COCO Pose AP",
        "contrasts": {k: list(v) for k, v in CONTRASTS.items()},
        "coverage": 1 - 0.05 / len(CONTRASTS),
        "paired_image_draws": DRAWS,
        "bootstrap_seed": SEED,
        "detectors": {
            yolo.name(s, a): sha(yolo.ROOT / "models" / yolo.name(s, a) / "model.json")
            for s, a, _ in TRIALS.values()
        },
    }


def proof(s, a, b):
    det, label = yolo.name(s, a), coord.label(s, b)
    det_proof = read(HERE / "detections" / det / "proof.json")
    spec = read(yolo.ROOT / "models" / det / "model.json")
    p = read(folder(s, a, b) / "proof.json")
    ref = read(coord.score_dir(s, b) / "proof.json")
    crop = HERE / "crops" / det / "proof.json"
    if not (
        (p["s16"], p["m04"], p["batch"], p["joint_group"]) == (det, label, 1, 4)
        and p["with_fp_opcode"] == det_proof["with_fp_opcode"] == 0
        and p["scores"]["images"] == det_proof["images"] == 5000
        and p["scores"]["box_threshold"] == det_proof["threshold"] == 0.25
        and p["scores"]["boxes"] == det_proof["boxes"] == read(crop)["n"]
        and p["inputs"] == sha(crop)
        and p["source"] == sha(HERE / "sources.json") == det_proof["source"]
        and p["qms"] == ref["qms"]
        and p["manifest"] == ref["manifest"]
        and spec["qms"] == det_proof["qms"]
        and spec["manifest"] == det_proof["manifest"]
        and sha(folder(s, a, b) / "outputs.npz") == p["outputs"]
        and sha(folder(s, a, b) / "s16-m04-matches.npz") == p["matches"]
    ):
        raise ValueError(f"Crossed inputs or scores changed for {det}-{label}")
    return p, det_proof


def score(s, a, b):
    from final06 import system_pose
    from final06.worklist import Job

    from .resume import wait_for_device

    if not (folder(s, a, b) / "proof.json").exists():
        import torch

        det, label = yolo.name(s, a), coord.label(s, b)
        bundle = (
            None
            if label == "vector"
            else (site_plan if b == "vector" else coord).folder(s, b)
        )
        root = system_pose.runtime(label) if bundle is None else bundle / "runtime"
        if (
            sha(root / "SHA256SUMS")
            != read(coord.score_dir(s, b) / "proof.json")["manifest"]
        ):
            raise ValueError("Changed M04 package")
        wait_for_device(Job("m04", det + "-" + label, "", (), 20992, quiet=True))
        torch.cuda.set_per_process_memory_fraction(
            3072 * 2**20 / torch.cuda.mem_get_info()[1]
        )
        system_pose.run(det, label, bundle=bundle)
    proof(s, a, b)


def contrasts(estimates):
    if (
        estimates.shape != (len(SEEDS), len(CELLS), DRAWS + 1)
        or not np.isfinite(estimates).all()
    ):
        raise ValueError("Missing or invalid AP draws")
    result = {}
    for name, weights in CONTRASTS.items():
        values = np.einsum("sij,i->sj", estimates, weights)
        avg = values.mean(axis=0)
        tail = 0.025 / len(CONTRASTS)
        result[name] = {
            "seeds": values[:, 0].tolist(),
            "delta": float(avg[0]),
            "ci": np.quantile(avg[1:], [tail, 1 - tail]).tolist(),
        }
    return result


def compare():
    weighted = scoring()[1].weighted_ap
    shared, rows, draws = {}, [], []
    for s, a, b in TRIALS.values():
        p, det = proof(s, a, b)
        name = folder(s, a, b).name
        ids, gt, obs, digest = resample(name, weighted, cache_dir=OUT / "draws")
        for k, v in (("ids", ids), ("gt", gt)):
            np.testing.assert_array_equal(shared.setdefault(k, v), v)
        metrics = p["scores"]
        if digest != p["matches"] or obs[0, 0] != metrics["AP"]:
            raise ValueError("AP replay mismatch")
        draws.append(obs[:, 0])
        rows.append(
            [
                s,
                a,
                b,
                name,
                metrics["boxes"],
                metrics["AP"],
                metrics["AP75"],
                metrics["wrists"],
                det["bytes"] + p["bytes"],
                det["qms"],
                p["qms"],
                digest,
            ]
        )
    write_csv(
        OUT / "scores.csv",
        [
            "seed",
            "YOLO",
            "M04",
            "id",
            "boxes",
            "AP",
            "AP75",
            "wrists",
            "bytes",
            "YOLO_QMS",
            "M04_QMS",
            "matches",
        ],
        rows,
    )
    effects = contrasts(np.stack(draws).reshape(len(SEEDS), len(CELLS), -1))
    write(
        OUT / "effects.json",
        {
            "plan": sha(OUT / "plan.json"),
            "scores": sha(OUT / "scores.csv"),
            "contrasts": effects,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", choices=["plan", "compare", *TRIALS])
    op = parser.parse_args().trial
    coord.validate()
    path = OUT / "plan.json"
    if op == "plan":
        if not path.exists() and any(
            (folder(*t) / "proof.json").exists() for t in TRIALS.values()
        ):
            raise ValueError("Cannot define a new plan after scoring")
        write(path, plan())
        print(sha(path))
        return
    if read(path) != plan():
        raise ValueError("Changed follow-up")
    if not (REVIEW / "delta-coco/verified.json").is_file():
        raise RuntimeError("Finish the deployment replay first")
    if op == "compare":
        return compare()
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    score(*TRIALS[op])


if __name__ == "__main__":
    main()
