"""Read-only audit and predefined models for the OCHuman named test split."""

import math
from collections import Counter
from pathlib import Path

from final06 import coordinate_plan as coord
from final06 import site_plan as site
from final06.protocol import PUB, read, sha, write
from final06.system_eval import HERE, LABELS, lock

from .control import OUT
from .plan import DATA, OCH, SEEDS

EXP = OUT / "ochuman"
DETECTORS = ("compact", "balanced", "w8")
GT = "gt"
STUDY = {
    coord.label(seed, arm): (seed, arm) for seed in SEEDS for arm in ("vector", "scale")
}
TRIALS = [
    (det, tag) for det in ("compact", "balanced", GT) for tag in (*STUDY, "w6467")
]
TRIALS += [("w8", "w8")]
MANIFEST = OCH / "manifest.json"


def split():
    p = read(OUT / "protocol.json")["external"]
    if sha(DATA) != p["test"] or sha(MANIFEST) != p["manifest"]:
        raise ValueError("Changed external split or manifest")
    return read(DATA)


def model(label):
    if label in STUDY:
        seed, arm = STUDY[label]
        if label == "vector":
            root = PUB / "06-m04-qat"
        else:
            root = (site if arm == "vector" else coord).folder(seed, arm) / "runtime"
        ref = "compact-" + label
    elif label in ("w6467", "w8"):
        root = PUB / "06-m04"
        ref = {"w6467": "balanced-w6467", "w8": "w8-w8"}[label]
    else:
        raise ValueError(label)
    return root, identity(root, label, HERE / "scores" / ref / "proof.json")


def identity(root, label, proof):
    record = read(proof)
    spec = read(root / "fixtures.json")
    weight = spec["profiles"][label]["weight"]
    file = root / "models" / (weight + ".qms")
    key = {
        "manifest": sha(root / "SHA256SUMS"),
        "qms": sha(file),
        "bytes": file.stat().st_size,
    }
    if (
        spec["files"][weight] != key["qms"]
        or any(record[k] != v for k, v in key.items())
        or record["source"] != sha(HERE / "sources.json")
        or record["batch"] != 1
        or record["with_fp_opcode"]
        or record.get("joint_group", 4) != 4
        or record.get("m04", record.get("profile")) != label
    ):
        raise ValueError(("Mismatched archived model", label))
    return key


def original():
    return {
        "s16": {
            tag: identity(PUB / "06-s16", tag, HERE / "detections" / tag / "proof.json")
            for tag in DETECTORS
        },
        "m04": {tag: model(tag)[1] for tag in (*STUDY, "w6467", "w8")},
    }


def records():
    images = sorted(split()["images"], key=lambda r: r["id"])
    files = {f["path"]: f for f in read(MANIFEST)["images"]}
    for r in images:
        key = "images/" + r["file_name"]
        f = OCH / key
        if (
            f.parent != OCH / "images"
            or not f.is_file()
            or files[key]["bytes"] != f.stat().st_size
            or sha(f) != files[key]["sha256"]
        ):
            raise ValueError(("Invalid test image", r["id"]))
        r["file_name"] = str(f)
    return images


def frame(image):
    h, w = image["height"], image["width"]
    return tuple(32 * math.ceil(n / max(h, w) * 20 + 0.5) for n in (h, w))


def audit():
    import cv2

    cv2.setNumThreads(1)
    src = lock()
    if src != read(HERE / "sources.json"):
        raise ValueError("Unexpected system release")
    ds, manifest = split(), read(MANIFEST)
    test = manifest["splits"]["test"]
    if ds["categories"][0]["keypoints"] != read(LABELS)["categories"][0][
        "keypoints"
    ] or test["sha256"] != sha(DATA):
        raise ValueError("Joint names or source differ")
    images = records()
    dims = Counter()
    ext = {}
    by_size = set()
    for im in images:
        f = Path(im["file_name"])
        pic = cv2.imread(str(f))
        if pic is None or pic.shape != (im["height"], im["width"], 3):
            raise ValueError(im["id"])
        ext[sha(f)] = im["id"]
        by_size.add(f.stat().st_size)
        dims["{}x{}".format(*frame(im))] += 1
    anns = ds["annotations"]
    if (
        len(ext) != test["images"]
        or len(anns) != test["people"]
        or [i["id"] for i in images] != list(range(1, 2232))
        or {a["id"] for a in anns} != set(range(1, 3820))
        or {a["image_id"] for a in anns} != set(range(1, 2232))
        or any(
            a["area"] <= 0
            or a["area"] != a["bbox"][2] * a["bbox"][3]
            or a["iscrowd"]
            or a["category_id"] != 1
            or len(a["keypoints"]) != 51
            or sum(v > 0 for v in a["keypoints"][2::3]) != a["num_keypoints"]
            for a in anns
        )
    ):
        raise ValueError("Unexpected OCHuman ground truth")
    vis = Counter(str(v) for a in anns for v in a["keypoints"][2::3])
    if dict(vis) != test["visibility"]:
        raise ValueError("Incorrect visibility")
    # A byte-identical file must have the same size. Hash every size candidate.
    overlaps = {}
    for part, n in (("train2017", 118287), ("val2017", 5000)):
        jpg = sorted((LABELS.parents[1] / part).glob("*.jpg"))
        if len(jpg) != n:
            raise ValueError((part, len(jpg)))
        similar = [p for p in jpg if p.stat().st_size in by_size]
        ids = sorted({ext[h] for p in similar if (h := sha(p)) in ext})
        overlaps[part] = {"files": n, "size_matches": len(similar), "test_ids": ids}
    extra = read(OCH / manifest["splits"]["val"]["annotation"])["images"]
    shared = sorted(
        {ext[h] for r in extra if (h := sha(OCH / "images" / r["file_name"])) in ext}
    )
    if shared != [1194]:
        raise ValueError(("Unexpected overlap", shared))
    out = {
        "test": sha(DATA),
        "manifest": sha(MANIFEST),
        "system": sha(HERE / "sources.json"),
        "images": len(images),
        "people": len(anns),
        "visibility": vis,
        "shapes": dict(sorted(dims.items())),
        "val_overlap": shared,
        "coco_bytes": overlaps,
        "models": original(),
        "comparisons": TRIALS,
        "primary": "compact scale minus vector, mean of fixed seeds",
        "draws": 10000,
        "seed": 1213,
        "alpha": 0.05,
    }
    write(EXP / "sources.json", src)
    write(EXP / "audit.json", out)
    print(out["images"], out["people"], vis, overlaps, len(dims), len(TRIALS))


if __name__ == "__main__":
    audit()
