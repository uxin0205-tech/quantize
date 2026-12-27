"""Re-score COCO and OCHuman on CPU from saved B1 integer outputs in an isolated directory."""

import argparse
import hashlib
import io
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from final06 import system_eval
from final06.protocol import read, sha, write
from final06.system_eval import BASE, HERE, RAW, official

from . import external
from .control import OUT
from .holdout import EXP
from .share import DATA, save_table

MEMO = OUT / "score-replay"


def sequence_digest(log):
    return hashlib.sha256(json.dumps(log, sort_keys=True).encode()).hexdigest()


def decode(path, case, p, identity):
    observed = path / "outputs.npz"
    det = p["s16"]
    folder = path.parents[1] / "crops" / det
    geo = folder / "geometry.npz"
    inputs = read(folder / "proof.json")
    if (
        p["inputs"] != sha(folder / "proof.json")
        or inputs["geometry"] != sha(geo)
        or p["outputs"] != sha(observed)
        or identity["source"] != sha(HERE / "sources.json")
        or p["batch"] != 1
        or p["joint_group"] != 4
        or p["with_fp_opcode"]
    ):
        raise ValueError(("Changed quantized trial", case))
    with np.load(geo, allow_pickle=False) as g:
        meta = dict(g)
    n = inputs["n"]
    root = path / "chunks"
    shapes = {
        "xy": (np.int16, (17, 2)),
        "score": (np.int16, (17,)),
        "selected": (np.int8, (17,)),
    }
    chunks = sorted(root.glob("*.json"))
    parts = {k: [] for k in shapes}
    offset = 0
    receipts = []
    for marker in chunks:
        label = read(marker)
        f = marker.with_suffix(".npz")
        count = min(512, n - offset)
        if (
            count <= 0
            or marker.stem != f"{offset:05}"
            or label
            != {"identity": identity, "n": count, "offset": offset, "sha256": sha(f)}
        ):
            raise ValueError(("Unverified chunk", case, marker.name))
        receipts.append(sha(marker))
        with np.load(f, allow_pickle=False) as saved:
            if set(shapes) != set(saved.files):
                raise ValueError("Unexpected score payload")
            for field, (kind, shape) in shapes.items():
                v = saved[field]
                if v.shape != (count, *shape) or v.dtype != kind:
                    raise ValueError(("Wrong output type", field))
                parts[field].append(v)
        offset += count
    if offset != n or n != p["scores"]["boxes"]:
        raise ValueError("Discontinuous B1 outputs")
    raw = {k: np.concatenate(v) for k, v in parts.items()}
    # Map to source coordinates without invoking poses.decode or a model.
    extent = meta.pop("scale")[:, None, :]
    center = meta.pop("center")[:, None, :]
    xy = raw["xy"].astype(np.float64) / np.array([192 * 128, 256 * 128])
    kp = np.empty((n, 17, 3), np.float32)
    kp[:, :, :2] = xy * extent + center - 0.5 * extent
    kp[:, :, 2] = np.ldexp(raw["score"].astype(np.float32), -15)
    meta["kp"] = kp
    meta["selected"] = raw["selected"].astype(np.uint8)
    with np.load(observed, allow_pickle=False) as old:
        if set(meta) != set(old.files):
            raise ValueError("Changed measurement fields")
        for k, v in meta.items():
            np.testing.assert_array_equal(v, old[k], strict=True)
    return meta, sequence_digest(receipts), len(chunks)


def audit(root, case):
    reference = case == "reference"
    path = root / "scores" / case
    record = HERE / "reference.json" if reference else path / "proof.json"
    p = read(record)
    scored = path / (BASE + "-scores.json")
    matches = path / (BASE + "-matches.npz")
    info = read(scored)
    expected = info["result"]
    if root == EXP:
        # external.evaluator writes the raw score first. external.evaluate
        # then adds the B1 input count and operating point to the run receipt.
        if reference or {"boxes", "box_threshold"}.intersection(expected):
            raise ValueError(("Unexpected OCHuman score fields", case))
        crops = read(EXP / "crops" / p["s16"] / "proof.json")
        boxes = EXP / "detections" / p["s16"] / "boxes.json"
        if crops["boxes"] != sha(boxes) or crops["n"] != len(external.boxes(p["s16"])):
            raise ValueError(("Changed OCHuman boxes", case))
        expected = {**expected, "boxes": crops["n"], "box_threshold": 0.25}
    elif root != HERE:
        raise ValueError("Unregistered evaluation")
    if (
        info["matches_sha"] != sha(matches)
        or expected != p["scores"]
        or p["source"] != sha(HERE / "sources.json")
    ):
        raise ValueError(("Incorrect aggregate", case))
    if reference:
        if (
            root != HERE
            or sha(RAW) != p["raw"]
            or round(p["scores"]["AP"], 3) != 70.941
        ):
            raise ValueError("Wrong system anchor")
        with np.load(RAW, allow_pickle=False) as f:
            data = dict(f)
        digest = ""
        parts = 0
        raw = p["raw"]
    else:
        identity = {
            k: p[k]
            for k in (
                "s16",
                "m04",
                "batch",
                "joint_group",
                "inputs",
                "manifest",
                "qms",
                "bytes",
                "source",
            )
        }
        if case != p["s16"] + "-" + p["m04"] or p["matches"] != info["matches_sha"]:
            raise ValueError("Mismatched model IDs")
        data, digest, parts = decode(path, case, p, identity)
        raw = p["outputs"]
    dataset = "COCO" if root == HERE else "OCHuman"
    source = system_eval.LABELS if root == HERE else external.DATA
    if info["source_sha"] != raw or info["annotations_sha"] != sha(source):
        raise ValueError("Annotation or output mismatched")
    scheme = {
        "set": dataset,
        "id": case,
        "record": sha(record),
        "score": sha(scored),
        "raw": raw,
        "chunks": parts,
        "chain": digest,
        "matches": sha(matches),
        "code": sha(Path(__file__)),
        "evaluator": sha(
            Path(system_eval.__file__) if root == HERE else Path(external.__file__)
        ),
    }
    key = MEMO / (sequence_digest(scheme) + ".json")
    if not key.exists():
        with TemporaryDirectory(dir=MEMO) as temp, redirect_stdout(io.StringIO()):
            work = Path(temp)
            scores = (official if root == HERE else external.evaluate)(work, data, raw)
            if scores != p["scores"]:
                raise ValueError(
                    ("Recomputed statistics differ", case, scores, p["scores"])
                )
            rerun = work / (BASE + "-matches.npz")
            with (
                np.load(rerun, allow_pickle=False) as a,
                np.load(matches, allow_pickle=False) as b,
            ):
                if set(a.files) != set(b.files):
                    raise ValueError("Different match fields")
                for field in a.files:
                    np.testing.assert_array_equal(a[field], b[field], strict=True)
            write(
                key, {"source": scheme, "scores": scores, "match_fields": len(a.files)}
            )
    note = read(key)
    if note["source"] != scheme or note["scores"] != p["scores"]:
        raise ValueError("Corrupt replay record")
    fields = ("images", "boxes", "after_nms", "AP", "AP50", "AP75", "AR")
    return {
        **scheme,
        **{k: note["scores"][k] for k in fields},
        "joints_from_integer": 0 if reference else 17 * len(data["ids"]),
        "fields": note["match_fields"],
        "receipt": sha(key),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--one")
    p.add_argument("--dataset", choices=("COCO", "OCHuman"))
    args = p.parse_args()
    if args.dataset and not args.one and not args.partial:
        p.error("Use --one or --partial for a single dataset")
    if read(HERE / "sources.json") != system_eval.lock():
        raise ValueError("Different system")
    MEMO.mkdir(exist_ok=True, parents=True)
    cases = [(HERE, "reference")] + [
        (base, fp.parent.name)
        for base in [HERE, EXP]
        for fp in sorted((base / "scores").glob("*/proof.json"))
    ]
    if args.dataset:
        base = HERE if args.dataset == "COCO" else EXP
        cases = [item for item in cases if item[0] == base]
    if args.one:
        ((root, name),) = [
            item
            for item in cases
            if item[1] == args.one and (args.dataset or item[0] == HERE)
        ]
        print(audit(root, name))
        return
    rows = []
    for i, (root, name) in enumerate(cases, 1):
        row = audit(root, name)
        rows.append(row)
        if i % 10 == 0 or i == len(cases):
            print(i, len(cases), row["set"], name, row["AP"], flush=True)
    if not args.partial:
        if (
            Counter(r["set"] for r in rows) != {"COCO": 181, "OCHuman": 22}
            or sum(not r["chunks"] for r in rows) != 1
        ):
            raise ValueError("Missing completed evaluations")
        save_table(DATA / "replay.csv", rows)


if __name__ == "__main__":
    main()
