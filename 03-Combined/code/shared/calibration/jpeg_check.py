"""Isolate decoder warnings on the MLB A probe and report a leave-affected-files-out check."""

import os
import tempfile

import numpy as np
import torch

from archive import setup_env
from region_layout import ROOT, read, write
from score_integer import rows_to_units

from .data import digest, study
from .selection import verify_ledgers


def diagnose(path):
    import cv2

    with tempfile.TemporaryFile() as log:
        orig = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            img = cv2.imread(str(path))
        finally:
            os.dup2(orig, 2)
            os.close(orig)
        log.seek(0)
        warning = log.read().decode(errors="replace").strip()
    if img is None or img.shape != (720, 1280, 3):
        raise ValueError(path)
    if not warning:
        return None
    from PIL import Image

    with Image.open(path) as source:
        source.load()
        if source.size != (1280, 720):
            raise ValueError("Pillow dimensions")
        y = np.asarray(source.convert("RGB"))[:, :, ::-1]
    with tempfile.TemporaryFile() as log:
        orig = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            repeat = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        finally:
            os.dup2(orig, 2)
            os.close(orig)
    diff = np.abs(img.astype(np.int16) - y)
    return {
        "warning": warning,
        "sha256": digest(path),
        "same_opencv_decode": bool(np.array_equal(repeat, img)),
        "pillow_max_channel_diff": int(diff.max()),
        "pillow_mean_channel_diff": float(diff.mean()),
        "shape": list(img.shape),
    }


def main():
    setup_env("s16")
    from metrics import ap, ball, batches, images_for, rows_for

    ref = read(ROOT.parent / "system/yolo_part/p5_joint/holdout-A.json")
    items = images_for("A")
    if len(items) != 512:
        raise ValueError("A membership")
    known = {}
    for path, _, _ in items:
        rec = diagnose(path)
        if rec is not None:
            if rec["sha256"] != ref[path.name] or not rec["same_opencv_decode"]:
                raise ValueError("Input decoding changed")
            known[path.name] = rec
    root = study("s16")
    lock = verify_ledgers("s16")
    cases = {}
    meta = [[(g, r) for _, g, r in batch] for batch in batches(items, 8)]
    for k in lock["formal_keys"]:
        directory = root / "formal" / k / "mlb_A"
        with np.load(directory / "pose.npz", allow_pickle=False) as data:
            predictions = [
                ([rows_to_units(torch.from_numpy(data[str(i)]))], [None] * len(m), m)
                for i, m in enumerate(meta)
            ]
        rows = rows_for(lambda x: x, predictions)
        total = read(directory / "scores.json")["results"]
        if abs(ap(rows, "ball")["AP50_95"] - total["ball_ap"]["AP50_95"]) > 1e-8:
            raise ValueError("AP mismatch")
        keep = [r for r in rows if r["image"] not in known]
        cases[k] = {
            "images": len(keep),
            "AP": 100 * ap(keep, "ball")["AP50_95"],
            "F1": 100 * ball(keep, 0.275)["f1"],
        }
    write(root / "jpeg_diagnostic.json", {"affected": known, "filtered": cases})
    print(known)
    for key in lock["formal_keys"][:3]:
        print(key, cases[key])


if __name__ == "__main__":
    main()
