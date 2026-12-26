"""CPU-only study using saved 06 predictions. No training or deployment changes."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .protocol import ROOT, RUN, read, sha, write
from .system_eval import (
    BASE,
    BOXES,
    CMP,
    HERE,
    LABELS,
    boxes_for,
    lock,
    official,
    scoring,
)

OUT = RUN / "thesis"
BOX = OUT / "person"
SWAP = OUT / "swap"
ARCHIVE = RUN / "overview/audit.json"
# The two columns are the sources of both coordinates and confidence before swapping.
PAIRS = {
    "uniform_to_table": ("uniform4", "table4"),
    "scale_to_table": ("lsq4", "table4"),
    "qat3": ("parent", "vector"),
    "qat4": ("mstart", "mvector"),
}
DETECTORS = (
    "reference",
    "w8",
    "balanced",
    "compact",
    "research",
    "yfour",
    "ynw4",
    "ynlsq4",
    "ynsd4",
    "ynlssd4",
    "ynf4",
    "yequal",
    "ygate",
    "yroll",
)


def check(condition, *info):
    if not condition:
        raise ValueError(info)


def validated():
    check(lock() == read(HERE / "sources.json"), "Source mismatch")
    data = read(ARCHIVE)
    check(set(DETECTORS[1:]) == set(data["y"]) - {"ylut"}, "Unexpected detector list")
    return data


def load_pose(label):
    folder = HERE / "scores" / ("compact-" + label)
    proof = read(folder / "proof.json")
    path = folder / "outputs.npz"
    check(
        proof["s16"] == "compact"
        and proof["m04"] == label
        and proof["batch"] == 1
        and proof["joint_group"] == 4
        and proof["outputs"] == sha(path)
        and proof["with_fp_opcode"] == 0
        and proof["source"] == sha(HERE / "sources.json"),
        label,
        "Input or score lineage changed",
    )
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    check(data["kp"].shape == (10750, 17, 3) and np.isfinite(data["kp"]).all(), label)
    check(
        data["selected"].shape == (10750, 17) and (data["selected"] < 48).all(), label
    )
    return data, proof


def paired(a, b):
    left, pa = load_pose(a)
    right, pb = load_pose(b)
    check(pa["inputs"] == pb["inputs"], a, b, "Crops changed")
    for key in ("ids", "bbox", "score", "area"):
        np.testing.assert_array_equal(left[key], right[key])
    return left, right, pa, pb


def replay(folder, name, source, annotation, fn):
    dest = folder / name
    if not dest.exists():
        folder.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "scores"
            path.mkdir()
            fn(path)
            path.rename(dest)
    info = read(dest / (BASE + "-scores.json"))
    check(
        info["source_sha"] == source
        and info["annotations_sha"] == annotation
        and info["matches_sha"] == sha(dest / (BASE + "-matches.npz"))
        and info["result"]["images"] == 5000
        and info["result"]["box_threshold"] == 0.25,
        "Evaluation cache mismatch",
        name,
    )
    print(name, "AP", round(info["result"]["AP"], 5), flush=True)
    return info["result"]


def person(name, data, score):
    rows = boxes_for(name)
    check(all(r["score"] >= 0.25 and r["category_id"] == 1 for r in rows), name)
    if name == "reference":
        digest = sha(BOXES)
    else:
        root = HERE / "detections" / name
        digest = sha(root / "boxes.json")
        m = data["y"][name]
        check(
            read(root / "proof.json")["qms"] == m["hash"] == sha(ROOT / m["path"]), name
        )

    def run(path):
        score.OUT = path
        score.evaluate(rows, BASE, False, 0.25, len(rows), digest)

    row = replay(
        BOX, name, digest, sha(LABELS.with_name("instances_val2017.json")), run
    )
    check(row["boxes"] == len(rows), name)
    if name == "reference":
        expected = read(CMP / "results/s16-main-scores.json")
        check(digest == expected["source_sha"], "Original detections differ")
        check(
            {**row, "code": "s16-main"} == expected["result"],
            "Original person scores differ",
        )
    return row


def hybrid(xy, conf):
    data, other, a, b = paired(xy, conf)
    data["kp"][..., 2] = other["kp"][..., 2]
    source = hashlib.sha256(data["kp"].tobytes()).hexdigest()
    label = f"xy-{xy}_score-{conf}"
    row = replay(
        SWAP, label, source, sha(LABELS), lambda path: official(path, data, source)
    )
    write(
        SWAP / label / "origin.json",
        {
            "xy": xy,
            "confidence": conf,
            "xy_sha": a["outputs"],
            "confidence_sha": b["outputs"],
            "crop_sha": a["inputs"],
            "kp_sha": source,
            "diagnostic": True,
        },
    )
    return row


def main():
    data = validated()
    score = scoring()[1]
    for name in DETECTORS:
        person(name, data, score)
    for a, b in PAIRS.values():
        hybrid(b, a)
        hybrid(a, b)
    print("CPU replay complete", flush=True)


if __name__ == "__main__":
    main()
