"""Fixed, annotated boxes on CrowdPose val. Transfer PCK, with no detector in the loop."""

import gc
import sys
from collections import defaultdict

import act_plan as p
import compact_steps
import numpy as np
import sweep_pose as sp
import width_sweep as w
from sweep_det import evidence

WORK = p.WORK / "widths" / "crowd"
ROOT = p.BASE / "mambapose" / "dataset/crowdpose"
SOURCE = p.ENGINE / "runs/m04/adaptive/transfer_val"
SAMPLES = WORK / "samples.npz"
KEYS = (
    tuple(f"w4x{b}" for b in p.BITS)
    + tuple(f"compact{b}" for b in p.BITS)
    + ("w4s7", "w2s7", "w8s7", "w4n7", "w4b7")
)
ANN = ROOT / "annotations/mmpose_crowdpose_val.json"
EXPECTED = p.read(SOURCE / "results.json")
VERIFY_FILE = WORK / "crops.json"


def info():
    assert EXPECTED["images"] == 2000 and EXPECTED["people"] == 7074
    assert p.sha(ANN) == EXPECTED["annotations"]
    assert (
        p.sha(p.BASE / "system/mamba_part/joint_study/transfer.py")
        == EXPECTED["data_source"]
    )
    assert p.sha(SOURCE / "predictions.npz") == EXPECTED["prediction_digest"]
    return {
        "split": "CrowdPose val",
        "images": 2000,
        "people": 7074,
        "labels": EXPECTED["annotations"],
        "rgb": EXPECTED["rgb_sha256"],
        "order_source": EXPECTED["prediction_digest"],
        "crop_code": EXPECTED["data_source"],
    }


def prepare():
    """Reproduce transfer.crowd_samples and check source crop hashes and order."""
    from hashlib import sha256

    import cv2
    from final06.system_pose import save

    cv2.setNumThreads(1)
    WORK.mkdir(exist_ok=True, parents=True)
    design = info()
    if VERIFY_FILE.exists():
        assert p.read(VERIFY_FILE) == dict(**design, samples=p.sha(SAMPLES))
        return
    source = p.read(ANN)
    assert source["categories"][0]["keypoints"][:12] == [
        f"{side}_{part}"
        for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
        for side in ("left", "right")
    ]
    records = defaultdict(list)
    for a in source["annotations"]:
        records[a["image_id"]].append(a)
    h = sha256()
    meta = defaultdict(list)
    rgb = np.empty((7074, 3, 256, 192), np.uint8)
    for image in source["images"]:
        frame = cv2.imread(str(ROOT / "images" / image["file_name"]))
        assert frame is not None
        for person in records[image["id"]]:
            x, y, bw, bh = person["bbox"]
            gt = np.asarray(person["keypoints"], np.float32).reshape(-1, 3)[:12]
            if person["iscrowd"] or min(bw, bh) <= 0 or not (gt[:, 2] > 0).any():
                continue
            s = min(192 / bw, 256 / bh) / 1.25
            warp = np.array(
                [[s, 0, 96 - (x + bw / 2) * s], [0, s, 128 - (y + bh / 2) * s]],
                np.float64,
            )
            chip = cv2.cvtColor(
                cv2.warpAffine(frame, warp, (192, 256)), cv2.COLOR_BGR2RGB
            )
            h.update(chip.tobytes())
            rgb[len(meta["order"])] = chip.transpose(2, 0, 1)
            meta["order"].append([image["id"], person["id"]])
            meta["matrix"].append(cv2.invertAffineTransform(warp))
            meta["side"].append(max(bw, bh))
            meta["gt"].append(gt)
    data = {k: np.asarray(v) for k, v in meta.items()}
    assert h.hexdigest() == design["rgb"]
    with np.load(SOURCE / "predictions.npz") as z:
        np.testing.assert_array_equal(z["image_person"], data["order"])
    assert np.unique(data["order"][:, 0]).size == 2000
    assert (data["gt"][:, :, 2] > 0).sum() == 64061
    save(SAMPLES, dict(**data, rgb=rgb))
    p.write(VERIFY_FILE, dict(**design, samples=p.sha(SAMPLES)))
    print(
        "Confirmed 2,000 images, 7,074 crops, 64,061 joint labels and exact RGB digest"
    )


def signature(name):
    assert name in KEYS
    return dict(
        name=name,
        weights=p.QMS["m04"],
        batch=sp.BATCH,
        inputs=p.sha(VERIFY_FILE),
        **evidence("uniform", __file__),
        predictor=p.sha(p.CODE / "sweep_pose.py"),
        settings=compact_steps.plan()
        if name.startswith("compact")
        else w.plan(name[:-1]),
    )


def stamp(name):
    return WORK / (name + ".json")


def verify(name):
    row = p.read(stamp(name))
    assert row["design"] == signature(name)
    assert row["raw"] == p.sha(stamp(name).with_suffix(".npz"))
    assert not any("float" in x for x in row["types"])
    assert sum(v[1] for v in row["scans"]) == 7074 * 847872
    tag, b = name[:-1], int(name[-1])
    if tag == "compact":
        compact_steps.check(row["sites"], b)
    else:
        w.check(tag, row["sites"], b)
    return row


def run():
    import torch
    from final06.system_pose import save

    with torch.inference_mode(), np.load(SAMPLES) as z:
        batch = torch.from_numpy(z["rgb"]).cuda()
        for name in KEYS:
            if stamp(name).exists():
                verify(name)
                continue
            tag, b = name[:-1], int(name[-1])
            base = p.load("m04")
            if tag == "compact":
                net, stats = compact_steps.install(base, b)
            else:
                net, stats = w.install(tag, base, b)
            vals, report = sp.predict(net, stats, batch)
            arr = stamp(name).with_suffix(".npz")
            save(arr, vals)
            p.write(stamp(name), dict(design=signature(name), raw=p.sha(arr), **report))
            verify(name)
            print(
                p.current(),
                name,
                "7074 people",
                sum(r["clipped"] for r in report["sites"]),
                "clips",
                flush=True,
            )
            del net, stats, base
            gc.collect()
            torch.cuda.empty_cache()


def score():
    import cv2

    def transform(points):
        xy = points.astype(np.float32) / 128
        pred = np.stack(
            [cv2.transform(x[None], m)[0] for x, m in zip(xy, matrices, strict=True)]
        )
        return np.linalg.norm(pred[:, 5:17] - gt[..., :2], axis=-1) / side

    with np.load(SAMPLES) as z:
        gt, side, matrices = z["gt"], z["side"][:, None], z["matrix"]
        _, index = np.unique(z["order"][:, 0], return_inverse=True)
        index = index.ravel()
    actual = gt[:, :, 2] > 0
    assert actual.sum() == 64061
    with np.load(SOURCE / "predictions.npz") as z:
        distance = transform(z["w8_w8_w8_w8__xy"])
        for level in (5, 10):
            control = EXPECTED["groups"]["all"]["scores"]["w8_w8_w8_w8"][
                f"PCK{level:02d}"
            ]
            assert abs(100 * (distance[actual] <= level / 100).mean() - control) < 1e-9
    scores = []
    audits = []
    dist = {}
    for name in KEYS:
        row = verify(name)
        with np.load(stamp(name).with_suffix(".npz")) as z:
            dist[name] = transform(z["xy"])
        audits.append(
            dict(
                pose=name,
                raw=row["raw"],
                record=p.sha(stamp(name)),
                **info(),
                state_clips=sum(v[0] for v in row["scans"]),
                clipped=sum(r["clipped"] for r in row["sites"]),
                extended_groups=sum(r.get("extended_groups", 0) for r in row["sites"]),
            )
        )
    rng = np.random.default_rng(1220)
    # An identical resampling of images for every method and joint mask.
    trials = 10000
    weights = np.empty((trials, 2000), np.float64)
    for row in weights:
        row[:] = np.bincount(rng.integers(2000, size=2000), minlength=2000)

    def per_image(mask):
        return np.bincount(index, weights=mask.sum(1), minlength=2000)

    for group, start, end in (("all", 0, 12), ("arms", 2, 6), ("wrists", 4, 6)):
        mask = actual & ((np.arange(12) >= start) & (np.arange(12) < end))
        denom = per_image(mask)
        for level in (10, 5):
            hits = np.stack([per_image((dist[n] <= level / 100) & mask) for n in KEYS])
            values = 100 * hits.sum(1) / mask.sum()
            boot = 100 * (hits @ weights.T) / (weights @ denom)
            for i, name in enumerate(KEYS):

                def diff(other, prefix, i=i, boot=boot, values=values):
                    j = KEYS.index(other)
                    low, high = np.percentile(boot[i] - boot[j], [2.5, 97.5])
                    return {
                        prefix + "delta": values[i] - values[j],
                        prefix + "low_95": low,
                        prefix + "high_95": high,
                    }

                scores.append(
                    dict(
                        pose=name,
                        pose_bits=int(name[-1]),
                        subset=group,
                        threshold=level / 100,
                        joints=mask.sum(),
                        hits=int(hits[i].sum()),
                        PCK=values[i],
                        **diff("w4x8", ""),
                        **diff("compact" + name[-1], "vs_G16_"),
                        **diff("w4x" + name[-1], "vs_G4_"),
                        images=2000,
                        people=7074,
                        draws=trials,
                        seed=1220,
                    )
                )
    p.table(p.OUT / "widths" / "crowdpose.csv", scores)
    p.table(p.OUT / "widths" / "crowdpose_audit.csv", audits)
    print(
        "CrowdPose",
        len(scores),
        "rows, averages verified against the original evaluator control",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    else:
        assert p.read(VERIFY_FILE) == dict(**info(), samples=p.sha(SAMPLES))
        if sys.argv[1:] == ["--score"]:
            score()
        else:
            assert sys.argv[1:] in ([], ["worker"])
            p.jobs()
            p.queue(__file__, "width-crowd", [stamp(n) for n in KEYS], run)
