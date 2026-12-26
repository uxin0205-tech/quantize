"""Audit the Joint4 schedule on official 06 crops with fixed image IDs."""

import argparse
import hashlib
import importlib
import os
import sys
from collections import Counter

import cv2
import numpy as np
import torch

from adaptive.resident_measure import standalone

from .protocol import OLD, RUN, SYSTEM, TRUTH, VIDEO, read, sha, write
from .runtime import GROUPS, verify_tree


def crops(limit=11, source=TRUTH):
    sys.path.insert(0, str(SYSTEM))
    from roi_stream import chips_from_frame
    from run_single_view import pose_chip, video_frames

    cv2.setNumThreads(1)
    data = read(source)
    total = sum(len(z["persons"]) for z in data)
    if source == TRUTH and (total, len(data)) != (1214, 294):
        raise ValueError("Unexpected reference sequence")
    indices = set(np.linspace(0, total - 1, num=min(limit, total), dtype=int).tolist())
    images, ids = [], []
    j = 0
    for (i, frame), row in zip(video_frames(VIDEO, None), data, strict=True):
        if row["frame_index"] != i:
            raise ValueError("Frame order changed")
        for k, person in enumerate(row["persons"]):
            if j in indices:
                (chip,) = chips_from_frame(frame, [person], pose_chip)
                images.append(chip.transpose(2, 0, 1))
                ids.append([i, k])
            j += 1
    if len(images) != len(indices) or len({tuple(t) for t in ids}) != len(ids):
        raise ValueError("Missing B1 inputs")
    return np.ascontiguousarray(np.stack(images)), ids


def run_one(folder, label, x, sizes):
    with standalone(folder) as infer:
        cli = importlib.import_module("stream_infer")
        model = cli.load_model(label, folder)
        hist = Counter()
        affine = model.affine

        def observe(key, z):
            if key == "model.model.reader.selector.0":
                hist[tuple(z.shape)] += 1
            return affine(key, z)

        model.affine = observe
        with infer.IntegersOnly() as guard:
            out = cli.evaluate(model, x, 1)
        if hist != Counter(
            {(1, g, 48, 24): count * len(x) for g, count in Counter(sizes).items()}
        ):
            raise ValueError(("Unexpected tile layout", label, hist))
        counts = model.counts.tolist()
        if sum(t for _, t in counts) != 847872 * len(x) or any(c for c, _ in counts):
            raise ValueError("Missing or saturated scan")
        row = {
            "sample_hashes": infer.digest(out),
            "scans": counts,
            "types": sorted(guard.types),
            "ops": guard.ops,
        }
        return {k: v.cpu() for k, v in out.items()}, row


@torch.inference_mode()
def check(label):
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    parent, profiles = GROUPS[label]
    new = RUN / label / "joint4"
    verify_tree(new)
    arr, ids = crops()
    x = torch.from_numpy(arr).cuda()
    report = {
        "manifest": sha(new / "SHA256SUMS"),
        "reference": sha(TRUTH),
        "source_manifest": sha(OLD / parent / "SHA256SUMS"),
        "rgb_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "samples": ids,
        "pairs_before": 17 * 48 * 24,
        "pairs_per_tile": 4 * 48 * 24,
        "cases": {},
    }
    for profile in profiles:
        a, ref = run_one(OLD / parent, profile, x, [17])
        b, info = run_one(new, profile, x, [4, 4, 4, 4, 1])
        if (
            a.keys() != b.keys()
            or set(a) != {"xy", "selected", "score"}
            or any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in a)
            or ref["scans"] != info["scans"]
        ):
            raise ValueError(("Different M04 readout", profile))
        report["cases"][profile] = info
        print("Matched Joint4", profile, len(x), flush=True)
    write(new.parent / "joint4-check.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", choices=tuple(GROUPS))
    check(p.parse_args().label)
