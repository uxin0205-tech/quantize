"""BBAT search-val original images. Keep the COCO person experiment intact."""

import fcntl
import gc
import os
from collections import defaultdict

from study import BASE, CONTROL, FP, FULL, PLAN, ROOT, WORK, read, sha, write
from study27.control import MAX_MB, MIB, OUT, current, require_idle, snapshot
from validate import backbone, integer, neck

LOCAL = WORK / "bbat"
SPLIT = "search-val"
BATCH = 8
INPUTS = LOCAL / "images.json"
RECEIPTS = LOCAL / "scores"
RAW = LOCAL / "outputs"
ORDER = "b32d5932cf5869bf821f4b4045a6a999d798f0482ce722d953f0f55299272bb3"


def originals():
    """Match the archived dev records by exact parameter identities and image order."""
    sources = {}
    models = read(PLAN)["models"]
    for folder in (
        "quantize/runs/final06/stepwise/dev",
        "backbone_ap",
        "neck_ap",
        "personhead_ap/measurements",
        "bbathead_ap/measurements",
        "z1fp/measurements",
        "yolo_qat/measurements",
    ):
        for path in sorted((BASE / folder).glob("*.json")):
            d = read(path)
            key = d.get("key")
            if d.get("view") != "dev" or key not in models:
                continue
            assert d["data"]["bbat"] == 600 and d["data"]["bbat_ids"] == ORDER
            if "qms" in d:
                assert d["qms"] == models[key]["qms_sha256"]
            else:
                assert d["one_class"]["sha256"] == models[key]["trimmed_sha256"]
            metrics = {k: d["metrics"][k] for k in ("ball_AP", "bat_AP")}
            saved = sources.setdefault(key, dict(metrics=metrics, reports={}))
            assert saved["metrics"] == metrics
            saved["reports"][str(path.relative_to(ROOT))] = sha(path)
    assert sources.keys() == models.keys()
    return sources


def data():
    import numpy as np
    from study27 import baseball

    with baseball.locations():
        from metrics import batches, images_for
        from region_dev import checksum
        from samples import group

        items = images_for(SPLIT)
        files = {p.name: [sha(p), sha(t)] for p, t, _ in items}
        frames = []
        meta = []
        for batch in batches(items, BATCH):
            frames.append(np.stack([x for x, _, _ in batch]))
            meta.append([(g, r) for _, g, r in batch])
    rows = [r for batch in meta for _, r in batch]
    ids = [r["image"] for r in rows]
    assert len(rows) == len(files) == len(set(ids)) == 600
    assert checksum(ids) == ORDER and len({group(n) for n in ids}) == 232
    assert sum(len(r["balls"]) for r in rows) == 362
    assert sum(len(r["bats"]) for r in rows) == 489
    write(
        INPUTS,
        dict(
            dataset="BBAT",
            split=SPLIT,
            flip=False,
            images=600,
            order=ORDER,
            groups=232,
            ball=362,
            bat=489,
            sources=[(n, *files[n]) for n in ids],
        ),
    )
    return frames, meta


def decode(arr, meta):
    import numpy as np
    import torch
    from metrics import rows_for
    from score_integer import rows_to_units

    assert arr.shape == (600, 300, 12) and np.isfinite(arr).all()

    def features():
        start = 0
        for items in meta:
            part = torch.from_numpy(arr[start : start + len(items)])
            if part.dtype == torch.int16:
                part = rows_to_units(part)
            assert part.dtype == torch.float32
            yield [part], [None] * len(items), items
            start += len(items)
        assert start == 600

    return rows_for(lambda x: x, features())


def save(keys, outputs, meta, refs):
    import numpy as np
    from metrics import ap

    rows = decode(outputs, meta)
    scores = {}
    for f in ("ball", "bat"):
        result = ap(rows, f)
        for tag in ("AP50_95", "AP50", "AP75"):
            scores[f + "_" + ("AP" if tag == "AP50_95" else tag)] = 100 * result[tag]
        scores[f + "_boxes"] = sum(len(r[f]) for r in rows)
    main = keys[0]
    raw = RAW / (main + ".npy")
    np.save(raw, outputs, allow_pickle=False)
    receipt = dict(
        dataset="BBAT",
        split=SPLIT,
        images=600,
        flip=False,
        inputs_sha256=sha(INPUTS),
        batch=BATCH,
        source=main,
        output_sha256=sha(raw),
        metrics=scores,
        plan_sha256=sha(PLAN),
    )
    for key in keys:
        if key != "fp32":
            for k, v in refs[key]["metrics"].items():
                assert abs(v - scores[k]) < 1e-7, (key, k, v, scores[k])
        write(RECEIPTS / (key + ".json"), dict(key=key, **receipt))
    print(
        current(),
        main,
        len(keys),
        "models",
        scores["ball_AP"],
        scores["bat_AP"],
        flush=True,
    )


def fp32(frames):
    import numpy as np
    import torch
    from pack_model import release

    net, digest, count = release("s16")
    assert count == 19891680 and sha(FP) == digest == read(PLAN)["fp32"]
    lut = (torch.arange(256, dtype=torch.float32) / 255).cuda()
    out = []
    for batch in frames:
        x = lut[torch.from_numpy(batch).cuda().long()]
        det = net(x, task="detect")["detect"]
        levels = det[1]["one2one"]["feats"]
        out.append(net.pose_head(list(levels))[0].cpu().numpy())
    return np.concatenate(out)


def plan_batches():
    # Compare digests from the already checked payloads, including each region's scales.
    plan = read(PLAN)
    groups = defaultdict(list)
    for key in plan["models"]:
        proof = read(WORK / "scores" / (key + ".json"))
        assert (
            proof["plan_sha256"] == sha(PLAN)
            and proof["payload"] == plan["models"][key]["trimmed_sha256"]
        )
        b, n, _, h = proof["region_digests"]
        groups[b, n, h].append(key)
    frames = defaultdict(list)
    for (b, n, h), keys in groups.items():
        frames[b].append((n, keys))
    for b in sorted(
        frames,
        key=lambda b: (
            not any(CONTROL in v for _, v in frames[b]),
            not any(FULL in v for _, v in frames[b]),
            -len(frames[b]),
        ),
    ):
        items = sorted(frames[b], key=lambda x: (x[0], CONTROL not in x[1]))
        for i in range(0, len(items), 12):
            yield items[i : i + 12]


def run_batch(batch, frames, meta, refs):
    import numpy as np
    import torch
    from infer import IntegersOnly

    models = read(PLAN)["models"]
    nets = [integer(keys[0], models[keys[0]]) for _, keys in batch]
    parts = [[] for _ in nets]
    for i, images in enumerate(frames):
        x = torch.from_numpy(images).cuda()
        shared = backbone(nets[0], x)
        last = None
        for j, (net, (n, keys)) in enumerate(zip(nets, batch, strict=True)):
            if n != last:
                levels = neck(net, shared)
                last = n
            output = net.head(levels, "pose")
            if i == 0:
                with IntegersOnly() as guard:
                    truth = net(x[:1], tasks=("pose",))["pose"]
                assert guard.ops and torch.equal(truth, output[:1]), keys
            assert output.dtype == torch.int16
            parts[j].append(output.cpu().numpy())
        if i % 16 == 15:
            s = snapshot()
            if s["free"] < 16384 or set(s["other"]) - {os.getpid()}:
                raise RuntimeError("GPU shared. Resume from completed batches.")
    for (_, keys), pred in zip(batch, parts, strict=True):
        save(keys, np.concatenate(pred), meta, refs)


def main():
    import torch

    refs = originals()
    frames, meta = data()
    RECEIPTS.mkdir(exist_ok=True, parents=True)
    RAW.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(current(), "inputs checked, waiting for GPU", flush=True)
    with (OUT / "gpu.lock").open("a+") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_idle()
        _, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(MAX_MB * MIB / total, 0)
        if not (RECEIPTS / "fp32.json").exists():
            save(["fp32"], fp32(frames), meta, refs)
        for batch in plan_batches():
            todo = [
                (n, keys)
                for n, keys in batch
                if any(not (RECEIPTS / (k + ".json")).exists() for k in keys)
            ]
            if not todo:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            print(
                current(),
                "starting",
                todo[0][1][0],
                len(todo),
                "unique heads",
                flush=True,
            )
            run_batch(todo, frames, meta, refs)
            print(
                current(),
                "finished",
                len(list(RECEIPTS.glob("*.json"))),
                "/103",
                flush=True,
            )
    assert len(list(RECEIPTS.glob("*.json"))) == 103
    print(current(), "all BBAT models complete", flush=True)


if __name__ == "__main__":
    assert __debug__
    main()
