"""Describe movement relative to the published system output with its person boxes fixed."""

import hashlib
import importlib
import os

import cv2
import numpy as np
import torch

from adaptive.resident_measure import standalone

from .pose_check import crops
from .protocol import PUB, RUN, TRUTH, read, sha, write
from .runtime import verify_tree

STUDY = RUN / "m04/study"


def geometry(data, ids):
    from run_single_view import pose_warp

    frames = {row["frame_index"]: row for row in data}
    points = []
    inverse = []
    for i, k in ids:
        person = frames[i]["persons"][k]
        x, y, right, bottom = map(round, person["bbox"])
        m = cv2.invertAffineTransform(pose_warp(right - x, bottom - y))
        m[:, 2] += np.array([x, y])
        inverse.append(m)
        points.append(person["keypoints"])
    return np.stack(inverse), np.asarray(points)


def displacement(pred, affine, reference):
    xy = pred["xy"].astype(np.float64) / 128
    conf = pred["score"].astype(np.float64) / 32768
    img = np.einsum("nji,nki->nkj", affine[:, :, :2], xy) + affine[:, None, :, 2]
    d = np.linalg.norm(img - reference[:, :, :2], axis=-1)
    reliable = reference[:, :, 2] >= 0.5
    return {
        "joints": d.size,
        "median_px": float(np.median(d)),
        "mean_px": float(d.mean()),
        "p90_px": float(np.percentile(d, 90)),
        "mean_confidence_abs_error": float(np.abs(conf - reference[:, :, 2]).mean()),
        "reliable_joints": int(reliable.sum()),
        "median_reliable_px": float(np.median(d[reliable])),
        "p90_reliable_px": float(np.percentile(d[reliable], 90)),
    }


@torch.inference_mode()
def evaluate(root, name, x):
    verify_tree(root)
    with standalone(root) as infer:
        cli = importlib.import_module("stream_infer")
        model = cli.load_model(name, root)
        with infer.IntegersOnly():
            reference = model(x[:1])
            model.counts.zero_()
            out = cli.evaluate(model, x, 1, graph=True)
        if any(not torch.equal(reference[k], out[k][:1]) for k in out):
            raise ValueError("First Joint4 graph replay failed")
        scans = model.counts.tolist()
        if any(a for a, _ in scans) or sum(b for _, b in scans) != 847872 * len(x):
            raise ValueError("Unexpected recurrence on video")
        return {k: t.cpu().numpy() for k, t in out.items()}, infer.digest(out)


def main():
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    rgb, ids = crops(1214)
    affine, reference = geometry(read(TRUTH), ids)
    x = torch.from_numpy(rgb).cuda()
    result = {
        "source": sha(TRUTH),
        "rgb": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "batch": 1,
        "frames": 294,
        "people": len(ids),
        "reference": "06 FP32 detection boxes and keypoints. Agreement only, no annotations.",
        "profiles": {},
    }
    for name in (
        "w8",
        "w6467",
        "qa_x",
        "parent",
        "vector",
        "plain",
        "rolled",
        "spatial",
        "previous",
    ):
        folder = (
            "06-m04"
            if name in ("w8", "w6467")
            else ("06-direction" if name == "qa_x" else "06-m04-qat")
        )
        root = PUB / folder
        rowfile = STUDY / "video" / (name + ".json")
        arrays, digests = evaluate(root, name, x)
        if name == "w8":
            w8 = arrays["selected"]
        row = {
            **displacement(arrays, affine, reference),
            "manifest": sha(root / "SHA256SUMS"),
            "hashes": digests,
            "changes_vs_w8": int((arrays["selected"] != w8).sum()),
        }
        if row["joints"] != 20638:
            raise ValueError("Incomplete sample")
        write(rowfile, row)
        result["profiles"][name] = row
        print(name, row["median_px"], row["changes_vs_w8"], flush=True)
    write(STUDY / "video.json", result)


if __name__ == "__main__":
    main()
