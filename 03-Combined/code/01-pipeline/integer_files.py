"""Identify each complete evaluation by its actual QMS2 stream and verify integer storage."""

import argparse
import io
import json
import math
from collections import Counter, defaultdict

import numpy as np

from adaptive import stream_decode as stream
from final06.protocol import PUB, ROOT, RUN, SOURCE, ZONES, read, sha, write
from final06.system_eval import HERE
from region_layout import region

from .control import OUT
from .holdout import EXP
from .share import DATA, save_table

WORK = OUT / "storage"
N_MATRIX = {"s16": (54, 42, 24, 33), "m04": (17, 21, 15, 10)}


def stream_info(path):
    blob = path.read_bytes()
    record = stream.recover(blob)
    h = stream.header_of(record["index.json"])
    # Read the stream directory directly, including 2-bit selector experiments.
    fields = stream.HEADER.unpack_from(blob)
    n = fields[5]
    aux = memoryview(blob)[stream.HEADER.size : stream.HEADER.size + fields[6]]
    body = stream.expand(aux)
    entries = list(stream.ENTRY.iter_unpack(body[-n * stream.ENTRY.size :]))
    parts, _ = stream.shape_info(h, entries)
    tag = h["model"]
    names = ZONES[tag]
    tensors = {e["key"]: e for e in h["entries"]}
    actual = {r["key"] for r in h["entries"] if region(tag, r) is not None}
    if (
        h["release_or_addon_sha256"] != SOURCE[tag][1]
        or tuple(h["region_policy"]) != names
    ):
        raise ValueError("Wrong parent or zone order")
    if {k for k, *_ in parts} != actual or len(parts) != len(actual):
        raise ValueError("Incomplete matrix archive")
    count = Counter()
    codes = Counter()
    groups = Counter()
    policy = {}
    for k, z, b, m, g in parts:
        if region(tag, tensors[k]) != names[z] or policy.setdefault(z, b) != b:
            raise ValueError("Unexpected weight width or zone assignment")
        count[z] += 1
        codes[z] += m
        groups[z] += g
    if tuple(count[i] for i in range(4)) != N_MATRIX[tag]:
        raise ValueError("Incomplete matrix coverage")
    wide = []
    storage = Counter()
    arrays = Counter()
    for k, dt, shape in h["arrays"]:
        if dt not in ("|i1", "<i2") or k.endswith("_tail") and math.prod(shape):
            raise ValueError("Floating point escape")
        arrays[dt] += 1
        storage[dt] += math.prod(shape) * np.dtype(dt).itemsize
        if dt == "<i2":
            wide.append(tensors[k.split("_")[0]]["name"])
    if storage.total() != len(record["weights.bin"]):
        raise ValueError("Mismatched integer payload")
    fixed = []
    if tag == "m04":
        sites = json.loads(record["sites.json"])
        with np.load(io.BytesIO(record["tables.npz"]), allow_pickle=False) as f:
            if set(sites.values()) != set(f.files):
                raise ValueError("Unmapped table")
            for k, v in f.items():
                if v.dtype != np.int16:
                    raise ValueError(k)
                fixed.append(v.size)
    return {
        "model": tag,
        "qms": sha(path),
        "bytes": len(blob),
        "policy": "/".join(str(policy[i]) for i in range(4)),
        "regions": len(policy),
        "matrices": count.total(),
        "matrix_values": codes.total(),
        "matrix_groups": groups.total(),
        "payload_sha256": h["payload_sha256"],
        "payload_bytes": storage.total(),
        "int8_arrays": arrays["|i1"],
        "int16_arrays": arrays["<i2"],
        "int16_values": storage["<i2"] // 2,
        "int16_fields": " | ".join(sorted(wide)),
        "extra_int16_tables": len(fixed),
        "extra_int16_table_values": sum(fixed),
        "max_storage_bits": 16 if wide or fixed else 8,
        "allow_float_escape": h["allow_tail"],
    }


def group_refs(base, kind):
    for p in sorted((base / kind).glob("*/proof.json")):
        item = read(p)
        if item["batch"] != 1 or item["with_fp_opcode"] or item["kernels"] <= 0:
            raise ValueError("Incorrect execution proof")
        if kind == "scores":
            model = "m04"
            label = item["m04"]
            if item["joint_group"] != 4 or item["machine"] != sha(
                p.parent / "machine.json"
            ):
                raise ValueError("Expected Joint4")
            if item["matches"] != sha(p.parent / "s16-m04-matches.npz"):
                raise ValueError("Incorrect AP replay archive")
        else:
            model = "s16"
            label = item["profile"]
            if item["threshold"] != 0.25 or item["boxes_sha256"] != sha(
                p.parent / "boxes.json"
            ):
                raise ValueError("Incorrect detector output")
        yield {
            "set": "COCO" if base == HERE else "OCHuman",
            "model": model,
            "trial": p.parent.name,
            "label": label,
            "qms": item["qms"],
            "bytes": item["bytes"],
            "kernels": item["kernels"],
            "triton_with_fp_opcodes": item["with_fp_opcode"],
            "proof": sha(p),
        }


def inspect(partial=False):
    cases = [
        entry
        for data in (HERE, EXP)
        for task in ("detections", "scores")
        for entry in group_refs(data, task)
    ]
    usage = defaultdict(list)
    for row in cases:
        usage[row["qms"]].append(row)
    files = {}
    for root in (PUB, RUN):
        for f in sorted(root.rglob("*.qms")):
            digest = sha(f)
            if digest in usage:
                files.setdefault(digest, f)
    if set(usage) != set(files):
        raise ValueError("An evaluated model is missing")
    report = []
    for i, (sig, source) in enumerate(files.items()):
        cache = WORK / "checked" / ("file-" + sig + ".json")
        if cache.exists():
            result = read(cache)
            if (result["source"], result["decoder"]) != (
                sha(ROOT / "study27/integer_files.py"),
                sha(ROOT / "adaptive/stream_decode.py"),
            ):
                raise ValueError("Different reader")
        else:
            d = stream_info(source)
            result = {
                "row": d,
                "source": sha(ROOT / "study27/integer_files.py"),
                "decoder": sha(ROOT / "adaptive/stream_decode.py"),
            }
            write(cache, result)
        row = result["row"]
        if sig != row["qms"] or any(
            (v["model"], v["bytes"]) != (row["model"], row["bytes"]) for v in usage[sig]
        ):
            raise ValueError("Wrong model bytes")
        report.append(
            {
                **row,
                "profiles": " | ".join(sorted({v["label"] for v in usage[sig]})),
                "evaluations": len(usage[sig]),
            }
        )
        if not (i + 1) % 10:
            print(i + 1, len(files), flush=True)
    counts = Counter((r["set"], r["model"]) for r in cases)
    print("files", Counter(r["model"] for r in report), "receipts", counts, flush=True)
    if partial:
        return
    if (
        counts["COCO", "m04"] != 180
        or counts["OCHuman", "m04"] != 22
        or counts["OCHuman", "s16"] != 3
    ):
        raise ValueError("Missing M04 trial or external detector")
    save_table(
        DATA / "integer-models.csv",
        sorted(report, key=lambda x: (x["model"], x["policy"], x["qms"])),
    )
    save_table(WORK / "all-bindings.csv", cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    inspect(p.parse_args().partial)
