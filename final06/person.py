"""B1 reference checks of the reduced S16 classifier and the sparse BBAT path."""

import argparse
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from adaptive.strict_div import coordinates
from infer import IntegersOnly, digest, network

from . import b1
from .protocol import RUN, SYSTEM, TRUTH, VIDEO, check, read, sha, write
from .s16_study import ARCHIVED, S, bank_for, selected
from .trim import trim


def settings():
    decision = read(S / "decision.json")
    entries = {**ARCHIVED, **selected()}
    default = next(k for k, v in entries.items() if v == decision["chosen"])
    return entries, default


def build():
    entries, default = settings()
    bank = bank_for(entries.values())
    results = {}
    for name, key in entries.items():
        full = S / "parents" / name
        if not full.exists():
            with TemporaryDirectory(dir=S) as tmp:
                raw = Path(tmp) / "raw"
                bank.export(key, raw)
                full.parent.mkdir(parents=True, exist_ok=True)
                raw.rename(full)
        bank.verify_file(key, full)
        reduced = trim(full, S / "packed" / name)
        if reduced != read(S / "dev" / (key + ".json"))["one_class"]:
            raise ValueError("Inconsistent detector")
        results[name] = {"key": key, **reduced}
        print(name, key, reduced["model_bytes"], flush=True)
    write(S / "reduction.json", {"default": default, "models": results})


def frames():
    if str(SYSTEM) not in sys.path:
        sys.path.insert(0, str(SYSTEM))
    from run_single_view import rect640_rgb, video_frames

    cv2.setNumThreads(1)
    for idx, frame in video_frames(VIDEO, None):
        rgb, geometry = rect640_rgb(frame)
        if rgb.shape != (3, 384, 672) or rgb.dtype != np.uint8:
            raise ValueError("Expected 06 B1 video shape")
        yield idx, frame, rgb, geometry


def sample():
    choose = set(np.linspace(0, len(read(TRUTH)) - 1, num=11, dtype=int).tolist())
    rgb = np.stack([pixels for i, _, pixels, _ in frames() if i in choose])
    if rgb.shape != (11, 3, 384, 672):
        raise ValueError("Expected 11 B1 frames")
    return torch.from_numpy(rgb).cuda(), hashlib.sha256(rgb.tobytes()).hexdigest()


def independent_people(net, levels):
    logits, boxes = [], []

    def track(k, x):
        result = linear(k, x)
        for i in range(3):
            if k == f"23.detect_head.one2one_cv3.{i}.2":
                logits.append(result.flatten(1, 2)[..., :1])
            if k == f"23.detect_head.one2one_cv2.{i}.2":
                n, h, w, _ = result.shape
                stride = (8, 16, 32)[i]
                coordinate = torch.arange(
                    h * w, device=result.device, dtype=torch.int32
                )
                anchor = (
                    torch.stack((coordinate % w, coordinate // w), -1) * b1.ONE
                    + b1.ONE // 2
                )
                xy = result.reshape(n, -1, 4)
                box = torch.cat((anchor - xy[..., :2], anchor + xy[..., 2:]), -1)
                boxes.append(
                    b1.rshift(box * stride, b1.F - 4).clamp(-32768, 32767).short()
                )
        return result

    linear = net.linear
    net.linear = track
    try:
        net.head(levels, "detect")
    finally:
        net.linear = linear
    score = b1.sigmoid(torch.cat(logits, 1), net.logistic)
    rows = torch.cat([torch.cat(boxes, 1), score, torch.zeros_like(score)], -1)[0]
    rows = rows[rows[:, 4] >= 8192]
    return rows[rows[:, 4].argsort(descending=True, stable=True)][None], logits


def example():
    h, w = 384, 672
    j = torch.arange(3 * h * w, dtype=torch.int32, device="cuda")
    return ((j * 37 + (j // w) * 19 + (j >> 8)) & 255).byte().reshape(1, 3, h, w)


@torch.inference_mode()
def verify():
    x, h = sample()
    selection = read(S / "reduction.json")
    records = {}
    for name, params in selection["models"].items():
        raw = S / "parents" / name
        dest = S / "packed" / name
        if params["sha256"] != sha(dest / "weights.bin") or params[
            "source_sha256"
        ] != sha(raw / "weights.bin"):
            raise ValueError("Wrong input model")
        _, parent = network(raw)
        _, model = network(dest)
        if model.unused or parent.unused:
            raise ValueError("Unknown metadata")
        cases = []
        with IntegersOnly() as guard:
            for i, pixels in enumerate(x.split(1)):
                top = parent.trunk(pixels)
                levels = model.trunk(pixels)
                if not all(torch.equal(a, b) for a, b in zip(top, levels, strict=True)):
                    raise ValueError("Shared trunk mismatch")
                expected, logits = independent_people(parent, top)
                actual = b1.people(model, levels, coordinates)
                for j, (z, v) in enumerate(zip(levels, logits, strict=True)):
                    if not torch.equal(
                        b1.classes(model, z, b1.DETECT + "3." + str(j)), v
                    ):
                        raise ValueError("Person score mismatch")
                dense = b1.pose(parent, top, coordinates, True)
                sparse = b1.pose(model, levels, coordinates)
                if not torch.equal(expected, actual) or not torch.equal(dense, sparse):
                    raise ValueError(("Integer path changed", name, i))
                if i == 0:
                    b1.check_geometry(model, levels, coordinates)
                cases.append(digest({"detect": actual, "pose": sparse}))
            output = b1.forward(model, example(), coordinates)
        records[name] = {
            "fixture": digest(output),
            "frame_hashes": cases,
            "ops": guard.ops,
            "types": sorted(guard.types),
        }
        print("B1 matched", name, len(x), flush=True)
        del parent, model
    write(
        S / "equivalence.json", {"inputs": h, "shape": [3, 384, 672], "cases": records}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "verify"))
    write(RUN / "source.json", check())
    (build if p.parse_args().action == "build" else verify)()
