"""Follow up the cache-only 4-fold screen with a COCO bbox test, without touching deployment.

Only the last four-channel integer projection changes, so the three feature maps
and class scores are shared. Require exact box-list agreement against ten independent
full-network runs before using this shortcut. This is never a Pose AP measurement.
"""

import argparse
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from final06.protocol import PUB, read, sha, write
from final06.system_catalog import write_csv
from final06.system_eval import BASE, HERE, LABELS, boxes_for, lock, scoring
from research06.shared import OUT as REVIEW

OUT = REVIEW / "projection"
FOLDS = REVIEW / "crop-folds"
ROI = REVIEW / "03-crop"
SEEDS = (1221, 1222, 1223)
STUDIES = {
    "codes": ("crop", "q"),
    "steps": ("crop", "m"),
    "equal": ("equal", "q"),
    "shuffle": ("shuffle", "q"),
}
CONTROLS = ["compact"] + [f"roi{s}{a}" for s in SEEDS for a in "ecs"]
EXTRA = [f"{a}{s}" for s in SEEDS for a in (*STUDIES, "mixed")]
CONTRASTS = [("codes", b) for b in ("compact", "both", "equal", "shuffle")] + [
    ("mixed", "codes")
]
TRIALS = CONTROLS + EXTRA
DRAWS = 10000
DRAW_SEED = 1213
RUNTIME = PUB / "06-s16"


def plan():
    prior = read(FOLDS / "complete.json")
    if prior["scores.csv"] != sha(FOLDS / "scores.csv") or prior["plan"] != sha(
        FOLDS / "plan.json"
    ):
        raise RuntimeError("Fold screen changed")
    return {
        "question": "Do frozen multipliers or stride-specific masks help person bbox AP?",
        "kind": "exploratory follow-up selected on train2017 cached features",
        "code": sha(Path(__file__)),
        "folds": sha(FOLDS / "complete.json"),
        "source": sha(HERE / "sources.json"),
        "runtime": sha(RUNTIME / "SHA256SUMS"),
        "original": sha(ROI / "box.json"),
        "training": sha(ROI / "plan.json"),
        "seeds": list(SEEDS),
        "order": TRIALS,
        "studies": {k: list(v) for k, v in STUDIES.items()},
        "mixed": ["codes", "steps", "codes"],
        "draws": DRAWS,
        "draw_seed": DRAW_SEED,
        "paired_contrasts": [list(c) for c in CONTRASTS],
        "coverage": 1 - 0.05 / len(CONTRASTS),
        "labels": sha(LABELS.with_name("instances_val2017.json")),
        "bbox_reference": {
            k: sha(HERE / "detections" / k / "proof.json") for k in CONTROLS
        },
    }


def train():
    import torch

    from bitstorage import decode_groups
    from research06 import yolo as y

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Head training is CPU only")
    torch.set_num_threads(1)
    ref = read(ROI / "box.json")
    if not (
        ref["features"] == sha(y.FEATURES)
        and ref["source"] == sha(Path(y.__file__))
        and y.SEEDS == SEEDS
        and y.N == 256
        and y.EPOCHS == 8
    ):
        raise ValueError("Different training data")
    write(OUT / "plan.json", plan())
    bank = y.bank_at()
    parent = bank.components(y.YCOMPACT)
    params, metrics = {}, []
    adam = torch.optim.Adam
    with np.load(y.FEATURES, allow_pickle=False) as z:
        for i, layer in enumerate(y.LAYERS):
            key = bank.names["graph.model." + layer + ".weight"]
            field = parent[key]
            alpha = torch.from_numpy(field["alphabet"]).float()
            t = {
                k: torch.from_numpy(z[k + str(i)])
                for k in ("x", "y", "base", "score", "q", "m", "bias")
            }
            params["bias" + str(i)] = t["bias"].numpy()

            def store_pair(tag, f, field=field, i=i):
                d = decode_groups(f, 256)
                if not (
                    np.array_equal(f["alphabet"], field["alphabet"])
                    and int(f["shift"].item()) == 14
                    and d["grid"].shape == (4, 64)
                    and d["mult"].shape == (4,)
                    and (d["mult"] > 0).all()
                ):
                    raise ValueError("Projection format changed")
                params[f"{tag}_{i}_q"] = d["grid"]
                params[f"{tag}_{i}_m"] = d["mult"]

            store_pair("compact", field)
            for seed in SEEDS:
                for arm in y.ARMS:
                    tag = y.name(seed, arm)
                    row = read(ROI / "fits" / (tag + ".json"))
                    if bank.info(tag)["sha256"] != row["bank"] or row[
                        "key"
                    ] != y.change(y.YCOMPACT, 2, tag):
                        raise ValueError("Different prior head")
                    store_pair(tag, bank.components(row["key"])[key])
                for code, (arm, free) in STUDIES.items():

                    def freeze(pair, free=free, **kwargs):
                        pair[int(free == "q")].requires_grad_(False)
                        return adam([p for p in pair if p.requires_grad], **kwargs)

                    tag = code + str(seed)
                    with patch.object(torch.optim, "Adam", freeze):
                        f, diag = y.fit_layer(t, field, alpha, seed, arm, 8 << i)
                    store_pair(tag, f)
                    frozen = "m" if free == "q" else "q"
                    if not (
                        np.array_equal(params[f"{tag}_{i}_{frozen}"], t[frozen].numpy())
                        and diag["steps"] == 128
                    ):
                        raise ValueError("Parameter freeze failed")
                    metrics.append(
                        [
                            seed,
                            code,
                            arm,
                            free,
                            8 << i,
                            diag["steps"],
                            diag["code_changes"],
                            diag["scale_changes"],
                        ]
                    )
                source = "steps" if i == 1 else "codes"
                for part in ("q", "m"):
                    params[f"mixed{seed}_{i}_{part}"] = params[
                        f"{source}{seed}_{i}_{part}"
                    ]
    if len(params) != 153 or len(metrics) != 36 or torch.cuda.is_initialized():
        raise ValueError("Projection training incomplete")
    write_csv(
        OUT / "train.csv",
        ["seed", "id", "arm", "trainable", "stride", "updates", "codes", "steps"],
        metrics,
    )
    np.savez_compressed(OUT / "heads.npz", **params)
    write(
        OUT / "trained.json",
        {
            "plan": sha(OUT / "plan.json"),
            "heads": sha(OUT / "heads.npz"),
            "train": sha(OUT / "train.csv"),
            "new_training_runs": 12,
            "mixed_without_refit": 3,
            "integer_only": all(v.dtype.kind == "i" for v in params.values()),
        },
    )
    print("12 trained, 3 assembled, 10 controls", flush=True)


def verify():
    trained = read(OUT / "trained.json")
    if not (
        read(OUT / "plan.json") == plan()
        and trained["plan"] == sha(OUT / "plan.json")
        and trained["heads"] == sha(OUT / "heads.npz")
        and trained["integer_only"]
        and trained["train"] == sha(OUT / "train.csv")
        and lock() == read(HERE / "sources.json")
    ):
        raise ValueError("Inputs changed")


def capture():
    import cv2
    import torch

    from adaptive.resident_measure import standalone
    from final06 import system_detect as detect
    from final06.runtime import verify_tree
    from final06.worklist import Job
    from research06.resume import wait_for_device

    verify_tree(RUNTIME)
    p = read(HERE / "detections/compact/proof.json")
    if p["manifest"] != sha(RUNTIME / "SHA256SUMS") or p["qms"] != sha(
        RUNTIME / "models/compact.qms"
    ):
        raise ValueError("Wrong detector")
    if (OUT / "features.json").exists():
        check_features()
        return
    wait_for_device(Job("s16", "projection", "", (), 20992, quiet=True))
    torch.cuda.set_per_process_memory_fraction(
        3072 * 2**20 / torch.cuda.mem_get_info()[1]
    )
    cv2.setNumThreads(1)
    images, shapes = detect.coco()
    rgb, _ = detect.camera()
    metadata, rows = [], []
    biases = {}
    with np.load(OUT / "heads.npz", allow_pickle=False) as z:
        for i in range(3):
            biases[i] = z["bias" + str(i)]
    with torch.inference_mode(), standalone(RUNTIME) as api:
        cli = importlib.import_module("stream_infer")
        with api.IntegersOnly():
            net = cli.load_model("compact", RUNTIME)
        b1 = importlib.import_module("b1")
        ops = importlib.import_module("integer_ops")
        if b1.PERSON != 8192 or ops.ONE != 2048:
            raise ValueError("Threshold or output units changed")
        for i in range(3):
            op = net.layers[f"{b1.DETECT}2.{i}.2"]
            if op.shift != 18 or not np.array_equal(op.bias.cpu().numpy(), biases[i]):
                raise ValueError("Different integer bias")
        for index, im in enumerate(images):
            frame = cv2.imread(str(LABELS.parents[1] / "val2017" / im["file_name"]))
            if frame is None or frame.shape[:2] != (im["height"], im["width"]):
                raise ValueError(im["id"])
            pixels, geom = rgb(frame)
            if pixels.shape[1:] != shapes[im["id"]]:
                raise ValueError("Resize geometry changed")
            metadata.append([im["id"], *frame.shape[:2], *geom])
            with api.IntegersOnly():
                levels = net.trunk(torch.from_numpy(pixels).cuda()[None])
                for i, z in enumerate(levels):
                    key = f"{b1.DETECT}2.{i}"
                    logits = b1.classes(net, z, f"{b1.DETECT}3.{i}")
                    score = ops.sigmoid(logits, net.logistic).reshape(-1)
                    keep = torch.nonzero(score >= b1.PERSON).flatten()
                    if not len(keep):
                        continue
                    x = net.cv(key + ".1", net.cv(key + ".0", z)).reshape(-1, 64)[keep]
                    op = net.layers[key + ".2"]
                    a, step = ops.recode(x, op.g)
                    x = (
                        a.view(*step.shape, op.g).int() * step[..., None].int()
                    ).view_as(x)
                    group = torch.stack(
                        [
                            torch.full_like(keep, index),
                            torch.full_like(keep, i),
                            keep,
                            torch.full_like(keep, z.shape[2]),
                            score[keep].long(),
                        ],
                        1,
                    )
                    rows.append(torch.cat((group.int(), x), 1).cpu().numpy())
            if (index + 1) % 250 == 0:
                print("B1 features", index + 1, "/ 5000", flush=True)
    values = np.concatenate(rows)
    order = np.lexsort((values[:, 2], values[:, 1], -values[:, 4], values[:, 0]))
    if values.shape[1] != 69 or len(metadata) != 5000:
        raise ValueError("Missing geometry or projected features")
    from final06.system_pose import save

    save(OUT / "selected.npz", {"values": values[order]})
    write(OUT / "geometry.json", metadata)
    write(
        OUT / "features.json",
        {
            "training": sha(OUT / "trained.json"),
            "data": sha(OUT / "selected.npz"),
            "geometry": sha(OUT / "geometry.json"),
            "candidates": len(values),
            "images": len(images),
            "batch": 1,
            "peak_MiB": torch.cuda.max_memory_reserved() / 2**20,
        },
    )


def check_features():
    c = read(OUT / "features.json")
    if not (
        c["training"] == sha(OUT / "trained.json")
        and c["data"] == sha(OUT / "selected.npz")
        and c["geometry"] == sha(OUT / "geometry.json")
        and c["images"] == 5000
        and c["batch"] == 1
    ):
        raise ValueError("Changed validation features")


def project():
    import torch

    from final06 import system_detect as detect
    from research06 import yolo

    check_features()
    _, candidates = detect.camera()
    frames = read(OUT / "geometry.json")
    with np.load(OUT / "selected.npz", allow_pickle=False) as f:
        v = torch.from_numpy(f["values"])
    with np.load(OUT / "heads.npz", allow_pickle=False) as f:
        params = {k: torch.from_numpy(f[k]) for k in f.files}
    idx, level, site, width, score = v[:, :5].T
    if not (
        (score >= 8192).all()
        and (score <= 32767).all()
        and set(level.tolist()) == {0, 1, 2}
    ):
        raise ValueError("Invalid threshold, class, or stride")
    center = torch.stack((site % width, site // width), 1).long() * 2048 + 1024
    lengths = torch.bincount(idx, minlength=5000).tolist()
    if len(lengths) != 5000:
        raise ValueError("Wrong COCO images")
    digests = {}
    for tag in TRIALS:
        decoded = torch.empty(len(idx), 6, dtype=torch.int16)
        decoded[:, 4] = score.short()
        decoded[:, 5] = 0
        for i in range(3):
            ix = level == i
            y = yolo.integer(
                v[ix, 5:],
                params[f"{tag}_{i}_q"],
                params[f"{tag}_{i}_m"],
                params[f"bias{i}"],
                18,
            )
            xy = torch.cat((center[ix] - y[:, :2], center[ix] + y[:, 2:]), 1)
            decoded[ix, :4] = ((xy * (8 << i) + 64) >> 7).clamp(-32768, 32767).short()
        result = []
        for row, (image, h, w, *geom) in zip(
            decoded.split(lengths), frames, strict=True
        ):
            if len(row):
                result.extend(
                    detect.decode(
                        row[None],
                        geom,
                        SimpleNamespace(shape=(h, w)),
                        image,
                        candidates,
                    )
                )
        if tag in CONTROLS:
            if result != boxes_for(tag):
                ref = boxes_for(tag)
                bad = next(((a, b) for a, b in zip(result, ref) if a != b), None)
                raise ValueError(
                    ("Cannot reproduce full detector", tag, len(result), len(ref), bad)
                )
            digests[tag] = sha(HERE / "detections" / tag / "boxes.json")
        else:
            path = OUT / "boxes" / (tag + ".json")
            write(path, result)
            digests[tag] = sha(path)
        print(
            "Verified" if tag in CONTROLS else "Projected", tag, len(result), flush=True
        )
    write(
        OUT / "boxes.json",
        {
            "features": sha(OUT / "features.json"),
            "digests": digests,
            "exact_replays": len(CONTROLS),
            "additional": len(EXTRA),
        },
    )


def compare():
    from final06.thesis_replay import replay

    check_features()
    receipt = read(OUT / "boxes.json")
    if not (
        receipt["features"] == sha(OUT / "features.json")
        and receipt["exact_replays"] == 10
    ):
        raise ValueError("Control checks missing")
    evaluator = scoring()[1]
    ann = read(OUT / "plan.json")["labels"]
    summary, matching = [], {}
    for tag in TRIALS:
        control = tag in CONTROLS
        root = (ROI if control else OUT) / "person"
        path = (
            (HERE / "detections" / tag / "boxes.json")
            if control
            else OUT / "boxes" / (tag + ".json")
        )
        digest = sha(path)
        if receipt["digests"][tag] != digest:
            raise ValueError("Changed projected boxes")
        pred = read(path)

        def evaluate(folder, pred=pred, digest=digest):
            evaluator.OUT = folder
            evaluator.evaluate(pred, BASE, False, 0.25, len(pred), digest)

        result = replay(root, tag, digest, ann, evaluate)
        summary.append(
            [
                tag,
                "full" if control else "projection",
                *[
                    result[k]
                    for k in ("boxes", "AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")
                ],
            ]
        )
        matching[tag] = root / tag / (BASE + "-matches.npz")
    write_csv(
        OUT / "scores.csv",
        ["id", "source", "boxes", "AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"],
        summary,
    )
    points = {r[0]: r[3] for r in summary}
    common, draws = {}, {}

    def get(code, s):
        tag = (
            "compact"
            if code == "compact"
            else (f"roi{s}c" if code == "both" else code + str(s))
        )
        if tag in draws:
            return draws[tag]
        with np.load(matching[tag], allow_pickle=False) as z:
            p = dict(z)
        for k in ("image_ids", "gt"):
            np.testing.assert_array_equal(common.setdefault(k, p[k]), p[k])
        if len(p["gt"]) != 5000 or abs(evaluator.weighted_ap(p) - points[tag]) > 1e-7:
            raise ValueError("Person AP replay")
        rng = np.random.default_rng(DRAW_SEED)

        def one():
            return evaluator.weighted_ap(
                p, np.bincount(rng.integers(0, 5000, 5000), minlength=5000)
            )

        path = OUT / f"draws-{tag}-{sha(matching[tag])}.npy"
        if not path.exists():
            arr = np.array([one() for _ in range(DRAWS)])
            temporary = path.with_suffix(".tmp.npy")
            np.save(temporary, arr)
            temporary.replace(path)
        arr = np.load(path, allow_pickle=False)
        rng = np.random.default_rng(DRAW_SEED)
        if (
            arr.shape != (DRAWS,)
            or not np.isfinite(arr).all()
            or abs(one() - arr[0]) > 1e-10
        ):
            raise ValueError("Draw replay")
        draws[tag] = np.r_[points[tag], arr]
        print("Person AP draws", tag, flush=True)
        return draws[tag]

    effects = {}
    for a, b in CONTRASTS:
        d = np.stack([get(a, s) - get(b, s) for s in SEEDS])
        avg = d.mean(0)
        tail = 0.025 / len(CONTRASTS)
        effects[a + "-" + b] = {
            "seeds": d[:, 0].tolist(),
            "delta": float(avg[0]),
            "ci": np.quantile(avg[1:], [tail, 1 - tail]).tolist(),
        }
    write(
        OUT / "effects.json",
        {
            "plan": sha(OUT / "plan.json"),
            "boxes": sha(OUT / "boxes.json"),
            "scores": sha(OUT / "scores.csv"),
            "contrasts": effects,
        },
    )


if __name__ == "__main__":
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    tasks = {
        "train": train,
        "capture": capture,
        "project": project,
        "compare": compare,
        "check": lambda: None,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=tasks)
    action = parser.parse_args().action
    if action != "train":
        verify()
    tasks[action]()
