"""Train only the 42 four-bit S16 fusion matrices. Read-only backbone and output heads."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from archive import setup_env
from final06.method_sweep import bank_for
from final06.protocol import BASE, RUN, read, sha, write
from final06.system_pose import save
from infer import network
from s16_integer import cat, enlarge

from .plan import ARMS, BATCH, HOLDOUT, PARENT, SEEDS, TEACHER, TRAIN, YOLO

CACHE = YOLO / "cache"


def bank_at():
    bank = bank_for("s16", [PARENT, TEACHER, BASE])
    bank.root = YOLO
    bank.store = YOLO / "bank"
    bank.store.mkdir(exist_ok=True, parents=True)
    return bank


def model(bank, key):
    with TemporaryDirectory(dir=YOLO) as tmp:
        out = Path(tmp) / key
        row = bank.export(key, out)
        bank.verify_file(key, out)
        if key == PARENT:
            ref = read(RUN / "followup/models/ynlsq4/model.json")
            if row["payload_sha256"] != ref["raw"]["payload_sha256"]:
                raise ValueError("Different LSQ4 parent")
        return network(out)[1], row["payload_sha256"]


def fusion(net, inputs):
    c3, c4, p5 = inputs
    p4 = net.c3("13", cat(enlarge(p5), c4))
    p3 = net.c3("16", cat(enlarge(p4), c3))
    m4 = net.c3("19", cat(net.down("17", p3), p4))
    m5 = net.c3("22", cat(net.down("20", m4), p5))
    return (p3, m4, m5)


def person_scores(net, features):
    out = []
    for i, z in enumerate(features):
        prefix = f"23.detect_head.one2one_cv3.{i}"
        for suffix in ("0.0", "0.1", "1.0", "1.1"):
            z = net.cv(f"{prefix}.{suffix}", z)
        out.append(net.linear(prefix + ".2", z)[..., 0])
    return out


def narrow(x):
    raw = x.detach().cpu().numpy()
    if raw.dtype != np.int32:
        raise TypeError(str(raw.dtype))
    return raw.astype(np.int16) if raw.min() >= -32768 and raw.max() <= 32767 else raw


def training_records():
    # Only the COCO slice is used for fitting. The historical receipt also covers MLB and BBAT.
    from unittest.mock import patch

    import samples

    from adaptive.data import inputs_manifest
    from final06.protocol import ROOT, SYSTEM

    locations = {}
    for k in ("DEFAULT", "PROBE", "EXTRA"):
        source = getattr(samples, k)
        if not source.is_dir():
            locations[k] = ROOT.parents[2] / "system" / source.relative_to(SYSTEM)
    with patch.multiple(samples, **locations) if locations else nullcontext():
        return inputs_manifest(TRAIN + HOLDOUT, 1221)


@torch.no_grad()
def capture():
    from metrics import batches

    items, receipt = training_records()
    if (
        receipt["image_digest"]
        != read(RUN / "thesis/review/03-crop/box.json")["images"]
    ):
        raise ValueError("Original training split changed")
    items = items["person"]
    names = [v[0].name for v in items]
    if len(set(names)) != TRAIN + HOLDOUT:
        raise ValueError("Nonunique samples")
    bank = bank_at()
    student, parent = model(bank, PARENT)
    teacher, target = model(bank, TEACHER)
    node = {}
    orig = student.cv

    def record(name, x, act=True):
        a = orig(name, x, act)
        if name in ("4.cv2", "6.cv2", "10.cv2"):
            node[name] = a
        return a

    student.cv = record
    prior = {}
    report = {
        "parent": parent,
        "teacher": target,
        "source": receipt["image_digest"],
        "samples": prior,
    }
    for split, subset in (("train", items[:TRAIN]), ("check", items[TRAIN:])):
        seen = []
        prior[split] = []
        for num, batch in enumerate(batches(subset, BATCH)):
            key = f"{split}-{num:03d}"
            data = CACHE / (key + ".npz")
            seq = [entry[2]["image"] for entry in batch]
            seen += seq
            rgb = torch.from_numpy(np.stack([v[0] for v in batch])).cuda()
            node.clear()
            student_levels = student.trunk(rgb)
            inp = tuple(node[k] for k in ("4.cv2", "6.cv2", "10.cv2"))
            teacher_levels = fusion(teacher, inp)
            score = person_scores(teacher, teacher_levels)
            if num < 2:
                for check, actual in (
                    (fusion(student, inp), student_levels),
                    (teacher.trunk(rgb), teacher_levels),
                ):
                    if not all(
                        torch.equal(x, y) for x, y in zip(check, actual, strict=True)
                    ):
                        raise ValueError("Cached feature path changed")
            arrays = {
                p + str(i): narrow(x)
                for p, a in (("x", inp), ("y", teacher_levels), ("l", score))
                for i, x in enumerate(a)
            }
            if num == 0:
                arrays.update(
                    {f"p{i}": narrow(x) for i, x in enumerate(student_levels)}
                )
                arrays["rgb"] = rgb.cpu().numpy()
            if data.exists():
                with np.load(data, allow_pickle=False) as old:
                    if set(old.files) != set(arrays) or not all(
                        np.array_equal(old[k], v) for k, v in arrays.items()
                    ):
                        raise ValueError(("Changed features", key))
            else:
                save(data, arrays)
            prior[split].append(
                {
                    "file": data.name,
                    "images": seq,
                    "count": len(batch),
                    "sha256": sha(data),
                }
            )
            if num % 15 == 0:
                print(split, num, len(seen), rgb.shape, flush=True)
        if sorted(seen) != sorted(z[0].name for z in subset):
            raise ValueError("Sample order lost data")
    write(CACHE / "index.json", report)
    print("captured", sum(len(x) for x in prior.values()), "batches", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["capture", "probe", "tune", "fit", "pack"])
    p.add_argument("arm", nargs="?", choices=ARMS)
    p.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    a = p.parse_args()
    setup_env("s16")
    torch.manual_seed(1227)
    YOLO.mkdir(exist_ok=True, parents=True)
    if a.action == "capture":
        return capture()
    from .joint import fit, package

    if a.action == "tune":
        from .joint import tune

        return tune()
    if a.action == "probe":
        return fit("joint", 1221, True)
    if a.arm is None or a.seed is None:
        p.error("arm and seed are required")
    return (fit if a.action == "fit" else package)(a.arm, a.seed)


if __name__ == "__main__":
    main()
