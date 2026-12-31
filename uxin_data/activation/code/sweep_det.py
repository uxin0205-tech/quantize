"""Replay S16 on all 28 original COCO shapes, retaining resumable integer rows."""

import os
import sys
from collections import defaultdict
from pathlib import Path
from time import monotonic

import act_plan as p
import numpy as np

BATCH = 16
OUT = p.WORK / "detectors"


def target(name):
    return OUT / name / "proof.json"


def sparse(out, ids, task):
    data = out.cpu().numpy()[:, :, :6]
    assert data.dtype == np.int16 and data.shape[0] == len(ids) and data.shape[-1] == 6
    i, j = np.nonzero(data[:, :, 4] >= (8192 if task == "detect" else 33))
    return np.column_stack((ids[i], data[i, j])).astype(np.int32)


def blocks(images):
    import torch

    for dim, group in images.items():
        path = p.COCO / "rgb" / (dim + ".npy")
        pixels = torch.from_numpy(np.load(path, mmap_mode="c"))
        samples = np.array([r["image_id"] for r in group["samples"]], dtype=np.int32)
        assert pixels.shape == (len(samples), 3, *map(int, dim.split("x")))
        for i in range(0, len(samples), BATCH):
            yield samples[i : i + BATCH], pixels[i : i + BATCH]


def verify_source():
    proof = p.sources()
    assert p.read(p.WORK / "sources.json") == proof
    images = p.read(p.IMAGES)["groups"]
    assert len(images) == 28 and sum(len(r["samples"]) for r in images.values()) == 5000
    for dim, group in images.items():
        assert p.sha(p.COCO / "rgb" / (dim + ".npy")) == group["hash"]
    return images


def validate_baseline(arrays):
    old = p.COCO / "predictions" / p.KEY["s16"]
    receipt = p.read(old.with_suffix(".json"))
    assert (
        receipt["inputs_sha256"] == p.sha(p.IMAGES)
        and receipt["payload"] == p.PAYLOAD["s16"]
    )
    assert receipt["predictions_sha256"] == p.sha(old.with_suffix(".npz"))
    with np.load(old.with_suffix(".npz")) as z:
        assert set(arrays) == set(z.files)
        for k, v in arrays.items():
            np.testing.assert_array_equal(v, z[k], err_msg=k)
    print(
        p.current(),
        "A8 reproduces all 5,000 COCO frames and all retained integer boxes",
        flush=True,
    )


def join_stats(rows):
    keys = ("values", "calls", "nonzero", "to_zero", "clipped")
    out = {}
    for items in rows:
        for r in items:
            desc = {k: v for k, v in r.items() if k not in keys}
            k = tuple(sorted(desc.items()))
            target = out.setdefault(k, dict(desc, **dict.fromkeys(keys, 0)))
            for z in keys:
                target[z] += r[z]
    return list(out.values())


def evidence(scope, code):
    probe = p.WORK / ("probe-" + scope + ".json")
    rec = p.read(probe)
    assert rec["ops_sha256"] == p.sha(p.CODE / "act_ops.py")
    if scope == "uniform":
        assert rec["features_sha256"] == p.sha(p.CODE / "boundaries.py")
    assert rec["sources"] == p.sha(p.WORK / "sources.json")
    return {"probe": p.sha(probe), "source": rec["sources"], "code": p.sha(Path(code))}


def infer(name, images):
    import torch
    from act_ops import install
    from final06.system_pose import save
    from infer import IntegersOnly
    from probe import execute

    folder = target(name).parent
    stamp = dict(
        name=name,
        batch=BATCH,
        qms=p.QMS["s16"],
        inputs=p.sha(p.IMAGES),
        **evidence(name[:-1], __file__),
    )
    if target(name).exists():
        proof = p.read(target(name))
        assert proof["design"] == stamp and proof["raw"] == p.sha(folder / "raw.npz")
        return
    net, stats = install(p.load("s16"), "s16", name)
    start = monotonic()
    print(p.current(), name, "COCO", flush=True)
    tasks = ("detect", "pose")
    pieces = defaultdict(list)
    ids = []
    stats_list = []
    guard = IntegersOnly()
    for offset, (take, raw) in enumerate(blocks(images)):
        if offset == 0:
            with guard:
                sample = execute(net, raw[:1].cuda(), "s16")
            assert guard.ops and net.used == set(net.layers)
            stats.reset()
        path = folder / "parts" / f"{offset:04}.json"
        file = path.with_suffix(".npz")
        if path.is_file():
            rec = p.read(path)
            assert (
                rec["design"] == stamp
                and rec["ids"] == take.tolist()
                and p.sha(file) == rec["file"]
            )
            with np.load(file) as f:
                values = dict(f)
        else:
            data = execute(net, raw.cuda(), "s16")
            if offset == 0:
                assert torch.equal(
                    data["detect"][0, data["detect"][0, :, 4] > 0],
                    sample["detect"][0, sample["detect"][0, :, 4] > 0],
                )
                assert torch.equal(data["pose"][0], sample["pose"][0])
            values = {k: sparse(data[k], take, k) for k in tasks}
            save(file, values)
            rec = {
                "design": stamp,
                "ids": take.tolist(),
                "file": p.sha(file),
                "sites": stats.report(),
            }
            assert (
                sum(r["kind"] == "input" for r in rec["sites"]) == len(net.layers) - 1
            )
            p.write(path, rec)
            stats.reset()
        for k in tasks:
            pieces[k].append(values[k])
        ids.extend(take.tolist())
        stats_list.append(rec["sites"])
        if (offset + 1) % 32 == 0 or len(ids) == 5000:
            print(
                p.current(),
                name,
                len(ids),
                "/5000",
                round(monotonic() - start, 1),
                "s",
                flush=True,
            )
    assert len(ids) == len(set(ids)) == 5000
    arrays = {"ids": np.array(ids), **{k: np.concatenate(v) for k, v in pieces.items()}}
    if name == "input8":
        validate_baseline(arrays)
    save(folder / "raw.npz", arrays)
    sites = join_stats(stats_list)
    assert all(r["calls"] == len(stats_list) for r in sites if r["kind"] == "input")
    p.write(
        target(name),
        {
            "design": stamp,
            "raw": p.sha(folder / "raw.npz"),
            "images": len(ids),
            "types": sorted(guard.types),
            "ops": guard.ops,
            "sites": sites,
            "shapes": len(images),
        },
    )
    print(
        p.current(),
        name,
        "YOLO done",
        "clipped",
        sum(r["clipped"] for r in sites),
        "values",
        sum(r["values"] for r in sites),
        flush=True,
    )


def main():
    import gc

    import torch

    images = verify_source()
    with torch.inference_mode():
        for name in os.environ["ACT_CASES"].split():
            infer(name, images)
            gc.collect()
            torch.cuda.empty_cache()


def dispatch(entry, callback, result, label):
    if sys.argv[1:] != ["worker"]:
        p.jobs()
        scope = sys.argv[1]
        names = (
            p.conditions(scope)
            if len(sys.argv) == 2
            else [p.label(scope, int(b)) for b in sys.argv[2:]]
        )
        os.environ["ACT_CASES"] = " ".join(names)
    names = os.environ["ACT_CASES"].split()
    p.queue(entry, label + "-" + names[0][:-1], [result(k) for k in names], callback)


if __name__ == "__main__":
    dispatch(__file__, main, target, "det")
