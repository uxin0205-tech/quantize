"""Replay the deployed delta pair on all COCO frames in a separate results tree.

Run 'detect' with the YOLO interpreter and 'crops', 'pose', 'verify' with MambaPose.
Only the runtime location and output directory change. The official 06 evaluator,
source lock, detector, crop transform, Joint4 path and integer audits are reused.
"""

import argparse
import fcntl
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from final06 import system_eval
from final06.protocol import COMMIT, ROOT, RUN, read, sha, write
from final06.runtime import verify_tree
from final06.worklist import Job

BASE = system_eval.HERE
WORK = RUN / "thesis/review"
OUT = WORK / "delta-coco"
RUNTIME = ROOT / "deploy/06-delta"
BOX = Path("detections/balanced")
CROP = Path("crops/balanced")
POSE = Path("scores/balanced-w6467")
N = 10639


def sources():
    if system_eval.lock() != read(BASE / "sources.json"):
        raise ValueError("The frozen system inputs changed")
    write(OUT / "sources.json", read(BASE / "sources.json"))
    if sha(OUT / "sources.json") != sha(BASE / "sources.json"):
        raise ValueError("Different input manifest")
    records = {}
    for tag, label, result in (("s16", "balanced", BOX), ("m04", "w6467", POSE)):
        bundle = RUNTIME / ("06-" + tag)
        verify_tree(bundle)
        spec = read(bundle / "fixtures.json")
        weight = spec["profiles"][label]["weight"]
        digest = sha(bundle / "models" / (weight + ".qms"))
        lut = WORK / "02-lut"
        rom = lut / "rom" / (tag + "-delta.bin")
        receipt = read(lut / (tag + "-deployment.json"))
        base = read(BASE / result / "proof.json")
        if not (
            spec["default"] == receipt["profile"] == label
            and sha(bundle / "SHA256SUMS") == receipt["manifest"] != base["manifest"]
            and digest == receipt["qms"] == base["qms"] == spec["files"][weight]
            and sha(rom) == receipt["rom"]
            and rom.stat().st_size == receipt["bytes"]
            and base["source"] == sha(BASE / "sources.json")
            and base["with_fp_opcode"] == 0
        ):
            raise ValueError(f"Unverified {tag} deployment")
        records[tag] = {
            k: receipt[k] for k in ("profile", "manifest", "qms", "rom", "bytes")
        }
    if sum(v["bytes"] for v in records.values()) != 145443:
        raise ValueError("Unexpected ROM size")
    plan = {
        "system": COMMIT,
        "source": sha(BASE / "sources.json"),
        "review": sha(WORK / "plan.json"),
        "deployments": records,
        "baselines": {p.name: sha(BASE / p / "proof.json") for p in (BOX, POSE)},
        "protocol": {"images": 5000, "threshold": 0.25, "batch": 1, "joint_group": 4},
    }
    write(OUT / "plan.json", plan)
    return records


def check_boxes(records):
    p = read(OUT / BOX / "proof.json")
    a = read(BASE / BOX / "proof.json")
    if not (
        p["manifest"] == records["s16"]["manifest"]
        and p["qms"] == a["qms"]
        and p["boxes_sha256"]
        == a["boxes_sha256"]
        == sha(OUT / BOX / "boxes.json")
        == sha(BASE / BOX / "boxes.json")
        and p["boxes"] == a["boxes"] == N
        and p["images"] == a["images"] == 5000
        and p["profile"] == a["profile"] == "balanced"
        and p["source"] == a["source"]
        and p["with_fp_opcode"] == 0
        and p["threshold"] == a["threshold"] == 0.25
        and p["batch"] == 1
        and p["shapes"].keys() == a["shapes"].keys()
    ):
        raise ValueError("Detector mismatch")
    for shape, digest in p["shapes"].items():
        file = BOX / "shapes" / (shape + ".json")
        if sha(OUT / file) != digest or sha(BASE / file) != a["shapes"][shape]:
            raise ValueError(f"Changed detector block {shape}")
        new, old = read(OUT / file), read(BASE / file)
        if new["ids"] != old["ids"] or new["predictions"] != old["predictions"]:
            raise ValueError(f"Different detector predictions at {shape}")
    return p


def check_crops():
    p = read(OUT / CROP / "proof.json")
    if p != read(BASE / CROP / "proof.json") or p["n"] != N:
        raise ValueError("Crop inputs differ")
    for k, filename in (("rgb", "rgb.npy"), ("geometry", "geometry.npz")):
        if sha(OUT / CROP / filename) != p[k]:
            raise ValueError(f"Corrupted {k} cache")


def verify(records):
    boxes = check_boxes(records)
    check_crops()
    x = read(OUT / POSE / "proof.json")
    ref = read(BASE / POSE / "proof.json")
    for k in (
        "s16",
        "m04",
        "batch",
        "joint_group",
        "qms",
        "bytes",
        "source",
        "inputs",
        "with_fp_opcode",
        "scores",
        "outputs",
        "matches",
    ):
        if x[k] != ref[k]:
            raise ValueError(f"Pose mismatch at {k}")
    if not (
        x["manifest"] == records["m04"]["manifest"]
        and x["batch"] == 1
        and x["joint_group"] == 4
        and x["inputs"] == sha(OUT / CROP / "proof.json")
        and x["scores"]["images"] == 5000
        and x["scores"]["boxes"] == N
        and x["scores"]["box_threshold"] == 0.25
        and x["machine"] == sha(OUT / POSE / "machine.json")
    ):
        raise ValueError("Incomplete Joint4 verification")
    for k, filename in (("outputs", "outputs.npz"), ("matches", "s16-m04-matches.npz")):
        if not (x[k] == sha(OUT / POSE / filename) == sha(BASE / POSE / filename)):
            raise ValueError(f"Corrupt or different {k}")
    cursor = 0
    for part in sorted((OUT / POSE / "chunks").glob("*.json")):
        chunk = read(part)
        old = read(BASE / POSE / "chunks" / part.name)
        if not (
            old["offset"] == chunk["offset"] == cursor
            and old["n"] == chunk["n"] > 0
            and chunk["identity"]["manifest"] == x["manifest"]
            and old["identity"]["manifest"] == ref["manifest"]
            and chunk["sha256"]
            == old["sha256"]
            == sha(part.with_suffix(".npz"))
            == sha(BASE / POSE / "chunks" / part.with_suffix(".npz").name)
        ):
            raise ValueError(f"Raw integer tensors differ at {cursor}")
        with np.load(part.with_suffix(".npz"), allow_pickle=False) as z:
            for key in ("xy", "score", "selected"):
                if (
                    z[key].shape[:2] != (chunk["n"], 17)
                    or z[key].dtype.kind not in "iu"
                ):
                    raise ValueError(f"Unexpected {key} layout")
        cursor += chunk["n"]
    if cursor != N:
        raise ValueError("Incorrect number of raw outputs")
    receipt = {
        "plan": sha(OUT / "plan.json"),
        "code": sha(Path(__file__)),
        "proofs": [sha(OUT / p / "proof.json") for p in (BOX, CROP, POSE)],
        "identical": [
            "boxes",
            "crops",
            "geometry",
            "xy",
            "score",
            "selected",
            "outputs",
            "matches",
            "scores",
        ],
        "shapes": len(boxes["shapes"]),
        "joints": cursor * 17,
        "fp_opcodes": [boxes["with_fp_opcode"], x["with_fp_opcode"]],
        "scores": x["scores"],
    }
    write(OUT / "verified.json", receipt)
    print("Deployment verified", cursor, x["scores"]["AP"])


def run(stage):
    records = sources()
    if stage == "check":
        print("Reference and deployments verified", sha(OUT / "plan.json"))
        return
    if stage == "verify":
        verify(records)
        return
    q = read(WORK / "04-main/queue.json")
    if q["running"] or any(j["status"] not in ("done", "reused") for j in q["jobs"]):
        raise RuntimeError("The original experiment has priority")
    if stage in ("detect", "pose"):
        from .resume import wait_for_device

        if stage == "detect":
            from final06 import system_detect as worker
        else:
            from final06 import system_pose as worker
        wait_for_device(Job("system", "delta-" + stage, "", (), 20992, quiet=True))
        import torch

        torch.cuda.set_per_process_memory_fraction(
            3072 * 2**20 / torch.cuda.mem_get_info()[1]
        )
    with ExitStack() as scope:
        scope.enter_context(patch.object(system_eval, "HERE", OUT))
        if stage == "crops":
            check_boxes(records)
            system_eval.prepare("balanced")
            check_crops()
            return
        scope.enter_context(patch.object(worker, "HERE", OUT))
        scope.enter_context(patch.object(worker, "PUB", RUNTIME))
        if stage == "detect":
            worker.run("balanced")
            check_boxes(records)
        else:
            worker.run("balanced", "w6467")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "detect", "crops", "pose", "verify"))
    stage = parser.parse_args().stage
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(stage)
