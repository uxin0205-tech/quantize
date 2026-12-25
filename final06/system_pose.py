"""Joint4 B1 on either reference boxes or detections from an integer S16 package."""

import argparse
import importlib
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from adaptive.machine import require_integer
from adaptive.precision import intermediate
from adaptive.resident_measure import standalone
from adaptive.strict_check import Trace

from .protocol import PUB, RUN, read, sha, write
from .runtime import verify_tree
from .system_eval import HERE, RAW, boxes_for, lock, official, scoring

SPLIT = 512


def runtime(label):
    if label.startswith(("bit-", "fit-")):
        return RUN / "aligned/layers" / label.partition("-")[0] / "runtime"
    if label in ("lsq4", "uniform4", "feature4", "table4"):
        return HERE / "methods/runtime"
    if label.startswith("qa_"):
        return PUB / "06-direction"
    if label in ("previous", "parent", "vector", "plain", "spatial", "rolled"):
        return PUB / "06-m04-qat"
    return PUB / "06-m04"


def inputs(det):
    folder = HERE / "crops" / det
    proof = read(folder / "proof.json")
    if (
        proof["profile"] != det
        or proof["source"] != sha(HERE / "sources.json")
        or lock() != read(HERE / "sources.json")
        or proof["rgb"] != sha(folder / "rgb.npy")
        or proof["geometry"] != sha(folder / "geometry.npz")
        or proof["n"] != len(boxes_for(det))
    ):
        raise ValueError("Input cache, detector or system reference changed")
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    with np.load(folder / "geometry.npz") as f:
        meta = dict(f)
    if (
        rgb.shape != (proof["n"], 3, 256, 192)
        or rgb.dtype != np.uint8
        or len(meta["ids"]) != len(rgb)
    ):
        raise ValueError("Wrong B1 input shape")
    return rgb, meta, sha(folder / "proof.json")


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    os.replace(f.name, path)


def block(net, replay, x):
    net.counts.zero_()
    outputs = [replay(chip) for chip in x.split(1)]
    scans = net.counts.tolist()
    if any(a for a, _ in scans) or sum(b for _, b in scans) != 847872 * len(x):
        raise ValueError(("Saturated or missing SS2D updates", scans))
    return {k: torch.cat([v[k] for v in outputs]).cpu().numpy() for k in outputs[0]}


@torch.inference_mode()
def infer(label, rgb, path, signature, probe, *, root=None):
    root = runtime(label) if root is None else root
    trace = Trace(intermediate)
    out = []
    with standalone(root) as api:
        cli = importlib.import_module("stream_infer")
        replay_type = importlib.import_module("graph_replay").Replay
        first = torch.from_numpy(rgb[:1].copy()).cuda()
        with trace.capture(), api.IntegersOnly() as guard:
            net = cli.load_model(label, root)
            eager = net(first)
            replay = replay_type(net, first, audit=api.IntegersOnly)
            test = replay(first)
            if any(not torch.equal(test[k], eager[k]) for k in eager):
                raise ValueError("Graph differs from B1 inference")
        for start in range(0, len(rgb), SPLIT):
            file = path / "chunks" / f"{start:05}.npz"
            log = file.with_suffix(".json")
            n = min(SPLIT, len(rgb) - start)
            if not probe and log.exists():
                if read(log) != {
                    "identity": signature,
                    "offset": start,
                    "n": n,
                    "sha256": sha(file),
                }:
                    raise ValueError("Inconsistent partial B1 result")
                with np.load(file) as f:
                    chunk = dict(f)
            else:
                x = torch.from_numpy(rgb[start : start + n].copy()).cuda()
                with api.IntegersOnly():
                    chunk = block(net, replay, x)
                if not probe:
                    save(file, chunk)
                    write(
                        log,
                        {
                            "identity": signature,
                            "offset": start,
                            "n": n,
                            "sha256": sha(file),
                        },
                    )
            out.append(chunk)
            print(label, start + n, len(rgb), flush=True)
    machine = trace.disassemble()
    summary = require_integer(machine["binaries"])
    if not probe:
        write(path / "machine.json", machine, mutable=True)
    print(
        "B1 integer graph",
        label,
        summary["kernels"],
        "kernels",
        sorted(guard.types),
        flush=True,
    )
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}, summary


def run(det, label, probe=False, *, bundle=None):
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rgb, meta, crops = inputs(det)
    folder = runtime(label) if bundle is None else bundle / "runtime"
    if bundle is not None:
        evidence = read(bundle / "model.json")
        if evidence["profile"] != label or evidence["manifest"] != sha(
            folder / "SHA256SUMS"
        ):
            raise ValueError("Wrong experimental M04 bundle")
    verify_tree(folder)
    spec = read(folder / "fixtures.json")
    weight = spec["profiles"][label]["weight"]
    model = folder / "models" / (weight + ".qms")
    if sha(model) != spec["files"][weight]:
        raise ValueError("Changed integer weights")
    signature = {
        "s16": det,
        "m04": label,
        "batch": 1,
        "joint_group": 4,
        "inputs": crops,
        "manifest": sha(folder / "SHA256SUMS"),
        "qms": sha(model),
        "bytes": model.stat().st_size,
        "source": sha(HERE / "sources.json"),
    }
    path = HERE / "scores" / f"{det}-{label}"
    if probe:
        rgb = rgb[:5]
    result, audit = infer(label, rgb, path, signature, probe, root=folder)
    evaluate, _, poses = scoring()
    raw = {
        "xy": torch.from_numpy(result["xy"]).float() / 128,
        "score": torch.from_numpy(result["score"]).float() / 32768,
    }
    meta["kp"] = poses.decode(
        None, "m04", raw, meta.pop("center")[: len(rgb)], meta.pop("scale")[: len(rgb)]
    )
    meta["selected"] = result["selected"].astype(np.uint8)
    if probe:
        if meta["kp"].shape != (len(rgb), 17, 3) or not np.isfinite(meta["kp"]).all():
            raise ValueError("Failed probe")
        print("B1 model, range, geometry and graph OK", meta["kp"][0, 0])
        return
    diagnostic = {}
    if det == "reference":
        with np.load(RAW) as ref:
            diagnostic = evaluate.diffs(dict(ref), meta)
    save(path / "outputs.npz", meta)
    raw_sha = sha(path / "outputs.npz")
    scores = official(path, meta, raw_sha)
    write(
        path / "proof.json",
        {
            **signature,
            "scores": scores,
            "diagnostic": diagnostic,
            "outputs": raw_sha,
            "with_fp_opcode": audit["with_fp_opcode"],
            "kernels": audit["kernels"],
            "machine": sha(path / "machine.json"),
            "matches": sha(path / "s16-m04-matches.npz"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "det", choices=("reference", "w8", "compact", "balanced", "research")
    )
    p.add_argument("pose")
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    if not args.pose.replace("_", "").replace("-", "").isalnum():
        p.error("Invalid profile")
    run(args.det, args.pose, args.probe)
