"""One forward view per COCO image. Keep only S16 boxes before scoring in image coordinates."""

import fcntl
import gc
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from study import (
    ANNOTATIONS,
    CACHE,
    CONTROL,
    FLOORS,
    FP,
    FULL,
    IMAGES,
    MODELS,
    PLAN,
    ROM,
    VENV,
    WORK,
    read,
    sha,
    write,
)
from study27.control import MAX_MB, MIB, OUT, current, require_idle, snapshot

PRED = WORK / "predictions"
PRED.mkdir(exist_ok=True)
C5 = "vp5_nh5_vp7_vh6"


def batches():
    """Group networks only by shared stages, with the two deployed references first."""
    yield ["fp32", FULL, CONTROL, C5]
    pending = [k for k in read(PLAN)["models"] if k not in (FULL, CONTROL, C5)]
    shared = [k for k in pending if k.startswith("vp6_nh5_")]
    yield shared
    for b in ("vp6", "vp5", "other"):
        group = [
            k
            for k in pending
            if k not in shared
            and (k.split("_")[0] if k.split("_")[0] in ("vp6", "vp5") else "other") == b
        ]
        for start in range(0, len(group), 10):
            yield group[start : start + 10]


def receipt(key):
    return PRED / (key + ".json")


def monitor(state, **more):
    completed = len(list(PRED.glob("*.json")))
    row = dict(last=current(), state=state, complete=completed, total=103, **more)
    write(WORK / "status.json", row, mutable=True)


def run():
    queue = list(batches())
    flat = sum(queue, [])
    assert len(flat) == len(set(flat)) == 103
    for number, group in enumerate(queue):
        while any(not receipt(k).is_file() for k in group):
            monitor("waiting", step=number)
            print(current(), "waiting for GPU", number, len(group), flush=True)
            with (OUT / "gpu.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                require_idle()
                cmd = [
                    str(VENV),
                    "-B",
                    "-u",
                    str(Path(__file__).resolve()),
                    str(number),
                ]
                with subprocess.Popen(cmd) as proc:
                    print(current(), "running", proc.pid, number, flush=True)
                    try:
                        while True:
                            try:
                                code = proc.wait(timeout=12)
                            except subprocess.TimeoutExpired:
                                s = snapshot()
                                monitor("running", step=number, pid=proc.pid, gpu=s)
                                if s["free"] < 16384 or set(s["other"]) - {proc.pid}:
                                    print(
                                        current(), "yielding to other work", flush=True
                                    )
                                    break
                                continue
                            if code:
                                monitor("error", step=number, code=code)
                                raise SystemExit(code)
                            if not all(receipt(k).is_file() for k in group):
                                raise RuntimeError("Missing results")
                            break
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            proc.wait()
    monitor("complete")
    print(current(), "finished", flush=True)


def save(key, arrays, meta):
    with NamedTemporaryFile(dir=PRED, suffix=".npz", delete=False) as tmp:
        np.savez(tmp, **arrays)
    dest = PRED / (key + ".npz")
    Path(tmp.name).replace(dest)
    assert len(arrays["ids"]) == len(set(arrays["ids"])) == 5000
    write(
        receipt(key),
        dict(
            key=key,
            images=5000,
            flip=False,
            inputs_sha256=sha(IMAGES),
            plan_sha256=sha(PLAN),
            script_sha256=sha(Path(__file__)),
            predictions_sha256=sha(dest),
            **meta,
        ),
    )


def matrix(dim):
    return torch.from_numpy(np.load(CACHE / (dim + ".npy"), mmap_mode="c"))


def baseline(images):
    from pack_model import release

    model, ckpt, n = release("s16")
    assert ckpt == sha(FP) == read(PLAN)["fp32"] and n == 19891680
    lut = (torch.arange(256, dtype=torch.float32) / 255).cuda()
    ids = []
    parts = defaultdict(list)
    for dim, g in images.items():
        pixels = matrix(dim)
        for j, im in enumerate(g["samples"]):
            out = model(lut[pixels[j : j + 1].cuda().long()], task="both")
            for name in ("detect", "pose"):
                rows = out[name][0][0, :, :6].cpu().numpy()
                assert np.isfinite(rows).all()
                keep = rows[:, 4] >= FLOORS[int(name == "pose")]
                if name == "detect":
                    keep &= rows[:, 5] == 0
                data = rows[keep]
                if len(data):
                    parts[name].append(
                        np.column_stack(
                            (np.full(len(data), im["image_id"], np.float64), data)
                        )
                    )
            ids.append(im["image_id"])
        print(current(), "FP32", dim, len(ids), flush=True)
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    save(
        "fp32",
        dict(ids=np.array(ids), **arrays),
        dict(checkpoint=ckpt, batch=1, parameters=n),
    )


def integer(key, ref):
    from direct16 import bind
    from infer import network

    p = MODELS / key
    assert sha(p / "weights.bin") == ref["trimmed_sha256"]
    name, net = network(p)
    assert name == "s16" and not net.unused
    return bind(net, ROM)


def backbone(net, pixels):
    # Split the original S16 trunk at the pyramid connections. All arithmetic
    # is the original integer implementation. Check against net.trunk below.
    from s16_integer import cat, max5

    x = net.layers["0.conv"].codes(pixels.permute(0, 2, 3, 1).contiguous(), None)
    x = net.cv("1", net.silu(x))
    c3 = net.c3("4", net.cv("3", net.c3("2", x)))
    c4 = net.c3("6", net.down("5", c3))
    c5 = net.c3("8", net.down("7", c4))
    stack = [net.cv("9.cv1", c5, False)]
    for _ in range(3):
        stack.append(max5(stack[-1]))
    x = net.cv("9.cv2", cat(*stack)) + c5
    left, right = net.cv("10.cv1", x).chunk(2, -1)
    return c3, c4, net.cv("10.cv2", cat(left, net.psa("10.m.0", right)))


def neck(net, inputs):
    from s16_integer import cat, enlarge

    c3, c4, p5 = inputs
    p4 = net.c3("13", cat(enlarge(p5), c4))
    p3 = net.c3("16", cat(enlarge(p4), c3))
    m4 = net.c3("19", cat(net.down("17", p3), p4))
    m5 = net.c3("22", cat(net.down("20", m4), p5))
    return p3, m4, m5


def head(net, features, task):
    from adaptive.strict_div import coordinates
    from final06 import b1

    if task == "detect":
        return b1.people(net, features, coordinates, development=True)
    return net.head(features, "pose")[:, :, :6].contiguous()


def sparse(out, ids, task):
    data = out.cpu().numpy()
    threshold = 8192 if task == "detect" else 33
    assert data.dtype == np.int16 and data.shape == (len(ids), data.shape[1], 6)
    i, j = np.nonzero(data[:, :, 4] >= threshold)
    return np.column_stack((ids[i], data[i, j])).astype(np.int32, copy=False)


def sweep(keys, images, refs):
    from adaptive.strict_div import coordinates
    from final06 import b1
    from infer import IntegersOnly

    nets = {k: integer(k, refs[k]) for k in keys}
    # Reuse exact common prefixes only after verifying every tensor, including
    # biases, multipliers and tables. Scope a cache to a single input batch.
    import hashlib

    digest = {}
    for k, net in nets.items():
        regions = [hashlib.sha256() for _ in range(4)]
        for name, (fields, shape) in sorted(net.src.raw.items()):
            layer = 0 if name == "graph.stride" else int(name.split(".")[2])
            index = (
                0
                if layer <= 10
                else 1
                if layer < 23
                else 2
                if ".detect_head." in name
                else 3
            )
            h = regions[index]
            h.update(str((name, shape)).encode())
            for label, value in sorted(fields.items()):
                h.update(str((label, value.dtype, value.shape)).encode())
                h.update(value.tobytes())
        digest[k] = [h.hexdigest() for h in regions]
    prefixes = defaultdict(list)
    for key, (b, n, d, p) in digest.items():
        prefixes[b].append(key)
    ids = []
    rows = defaultdict(list)
    lookup = {}
    for key, (b, n, d, p) in digest.items():
        lookup[key] = {"detect": (b, n, d, "detect"), "pose": (b, n, p, "pose")}
    tokens = sorted({h for z in lookup.values() for h in z.values()})
    total = len(tokens)
    started = time.monotonic()
    print(
        current(),
        "validating",
        len(keys),
        "models",
        len(prefixes),
        "backbones",
        total,
        "outputs",
        flush=True,
    )
    size = 16
    # A round can span multiple GPU time slots. Restore only complete input
    # batches from the exact same images, model tensors and inference code.
    signature = hashlib.sha256(
        repr(
            (sha(IMAGES), sha(PLAN), sha(Path(__file__)), digest, size, tokens)
        ).encode()
    ).hexdigest()
    resume = WORK / "checkpoints" / (signature + ".npz")
    resume.parent.mkdir(exist_ok=True)
    if resume.is_file():
        with np.load(resume, allow_pickle=False) as old:
            assert old["signature"].item() == signature
            ids = old["ids"].tolist()
            for j, token in enumerate(tokens):
                rows[token].append(old[f"rows{j}"])
        print(current(), "restored", len(ids), "images", flush=True)
    restored = len(ids)
    processed = 0
    for dim, group in images.items():
        pixels = matrix(dim)
        samples = np.array([r["image_id"] for r in group["samples"]], dtype=np.int32)
        for start in range(0, len(samples), size):
            take = samples[start : start + size]
            processed += len(take)
            if processed <= restored:
                assert take.tolist() == ids[processed - len(take) : processed]
                continue
            assert processed == len(ids) + len(take)
            x = pixels[start : start + size].cuda()
            seen = set()
            for backbone_id, variants in prefixes.items():
                shared = backbone(nets[variants[0]], x)
                last = None
                for k in variants:
                    net = nets[k]
                    if last != digest[k][1]:
                        levels = neck(net, shared)
                        last = digest[k][1]
                    if not ids:
                        with IntegersOnly() as guard:
                            compare = net.trunk(x[:1])
                            assert all(
                                torch.equal(a[:1], b)
                                for a, b in zip(levels, compare, strict=True)
                            )
                            ref_det = b1.people(net, compare, coordinates)
                            ref_pose = net.head(compare, "pose")[0, :, :6]
                            assert guard.ops > 0
                    for t, token in lookup[k].items():
                        if token not in seen or not ids:
                            out = head(net, levels, t)
                            if not ids:
                                if t == "detect":
                                    assert torch.equal(
                                        out[0, out[0, :, 4] > 0], ref_det[0]
                                    )
                                else:
                                    assert torch.equal(out[0], ref_pose)
                            if token not in seen:
                                rows[token].append(sparse(out, take, t))
                                seen.add(token)
            assert len(seen) == total
            ids.extend(take.tolist())
            if len(ids) // 320 != (len(ids) - len(take)) // 320 or len(ids) == 5000:
                with NamedTemporaryFile(dir=resume.parent, delete=False) as f:
                    np.savez(
                        f,
                        ids=np.asarray(ids),
                        signature=signature,
                        **{
                            f"rows{j}": np.concatenate(rows[t])
                            for j, t in enumerate(tokens)
                        },
                    )
                Path(f.name).replace(resume)
            if len(ids) // 160 != (len(ids) - len(take)) // 160 or len(ids) == 5000:
                dt = time.monotonic() - started
                print(
                    current(),
                    keys[0],
                    len(keys),
                    "models",
                    len(ids),
                    "/5000",
                    round(dt, 1),
                    "s",
                    flush=True,
                )
        del pixels
    arrays = {token: np.concatenate(parts) for token, parts in rows.items()}
    for k in keys:
        selected = {t: arrays[token] for t, token in lookup[k].items()}
        save(
            k,
            dict(ids=np.array(ids), **selected),
            dict(
                payload=refs[k]["trimmed_sha256"],
                region_digests=digest[k],
                batch=size,
                integer_probe=True,
            ),
        )
    print(
        current(),
        "saved",
        len(keys),
        "peak MiB",
        round(torch.cuda.max_memory_reserved() / MIB),
        flush=True,
    )


def worker(step):
    global np, torch
    import numpy as np
    import torch

    free, total = torch.cuda.mem_get_info()
    assert free > (MAX_MB + 16384) * MIB
    torch.cuda.set_per_process_memory_fraction(MAX_MB * MIB / total, 0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    plan = read(PLAN)
    data = read(IMAGES)
    assert data["annotations"] == plan["annotations"] == sha(ANNOTATIONS)
    images = data["groups"]
    todo = [k for k in list(batches())[step] if not receipt(k).exists()]
    with torch.inference_mode():
        if "fp32" in todo:
            baseline(images)
            todo.remove("fp32")
            gc.collect()
            torch.cuda.empty_cache()
        if todo:
            torch.backends.cudnn.deterministic = True
            sweep(todo, images, plan["models"])


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:]:
        worker(int(sys.argv[1]))
    else:
        run()
