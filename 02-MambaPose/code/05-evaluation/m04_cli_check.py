"""Verify package CLI outputs on an irregular batch of real baseball people."""

import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from region_layout import ROOT, read

from .data import digest
from .m04_data import prepare, receipt
from .m04_external import ORIGIN
from .m04_secondary import ROOT as DATA

CHECKS = (
    ("m04-ans", "infer.py", ("--weights", "weights/compact"), "a8"),
    ("m04-ans", "activation_infer.py", ("--profile", "balanced"), "balanced"),
    ("m04-inputs", "activation_infer.py", ("--profile", "compact"), "compact"),
    ("m04-ans", "activation_infer.py", ("--profile", "range8"), "range8"),
    ("m04-mirror", "infer.py", ("--weights", "weights/mixed"), "mixed"),
)


def test():
    src = DATA / "video"
    target = src / "predictions.npz"
    if read(src / "results.json")["prediction_digest"] != digest(target):
        raise ValueError("Wrong reference outputs")
    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples

    rgb = []
    ids = []
    for image, _, meta in ball_samples():
        rgb.append(image)
        ids.append([meta["image"], meta["person"]])
    pixels = np.stack(rgb)
    if (
        hashlib.sha256(pixels.tobytes()).hexdigest()
        != read(src / "results.json")["rgb_sha256"]
    ):
        raise ValueError("Different video crops")
    pos = np.linspace(0, len(ids) - 1, 11, dtype=int)
    sample = np.ascontiguousarray(pixels[pos].transpose(0, 3, 1, 2))
    record = {
        "locations": pos.tolist(),
        "rgb_sha256": hashlib.sha256(sample.tobytes()).hexdigest(),
        "outputs": {},
    }
    root = ROOT / "release_adaptive"
    with (
        TemporaryDirectory(dir=DATA) as work,
        np.load(target, allow_pickle=False) as truth,
    ):
        if not np.array_equal(truth["image_person"], np.asarray(ids)):
            raise ValueError("Expected the original person order")
        original = Path(work) / "people.npy"
        np.save(original, sample, allow_pickle=False)
        for name, script, flags, key in CHECKS:
            output = Path(work) / (key + ".npz")
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    script,
                    *flags,
                    "--audit",
                    "--input",
                    str(original),
                    "--out",
                    str(output),
                ],
                cwd=root / name,
                check=True,
            )
            scores = {}
            with np.load(output, allow_pickle=False) as out:
                if set(out.files) != {"xy", "selected", "score"}:
                    raise ValueError("Invalid response fields")
                for field in out.files:
                    x = out[field]
                    y = truth[key + "__" + field][pos]
                    if x.dtype != y.dtype or not np.array_equal(x, y):
                        raise ValueError((key, field, "Batch or package mismatch"))
                    scores[field] = hashlib.sha256(x.tobytes()).hexdigest()
            record["outputs"][key] = {
                "folder": name,
                "flags": list(flags),
                "checks": scores,
            }
            print("Verified real crops", key, flush=True)
    receipt(DATA / "cli.json", record)


if __name__ == "__main__":
    test()
