"""Store M04 signed-table models with the same lossless QMS2 format and rank rules."""

import argparse
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bitstorage import load_fields, unpack
from region_layout import REGIONS, read, region

from .data import digest
from .m04_data import TAG, receipt
from .mirror_codec import EXPLICIT, IMPLICIT, decode_groups
from .mirror_data import ROOT
from .mirror_package import NAME, OUT, variants
from .package import verify_bundle
from .stream_decode import header_of, recover, shape_info
from .stream_fit import OPTIONS, exercise, read_model, stream

DEST = ROOT / "stream"


def inputs(folder):
    raw = read_model(folder)
    header = header_of(raw["index.json"])
    fields = load_fields(folder, header)
    positions = {n: i for i, (n, _, _) in enumerate(header["arrays"])}
    entries, indices, scales = [], [], []
    for e in header["entries"]:
        area = region(TAG, e)
        if not area:
            continue
        zone = list(REGIONS[TAG]).index(area)
        key, size = e["key"], math.prod(e["shape"])
        current = {
            s[len(key) + 1 :]: v for s, v in fields.items() if s.startswith(key + "_")
        }
        codec = int(current["codec"].item()) if "codec" in current else 8
        bits = codec & 15
        if not (
            (zone == 3 and codec == 8)
            or (
                zone < 3 and bits in (3, 4) and codec - bits in (32, EXPLICIT, IMPLICIT)
            )
        ):
            raise ValueError(("Unknown direction rule", key, codec))
        mat = decode_groups(current, size)
        if mat["grid"].size != size or mat["tail"].size:
            raise ValueError("Unrecognized matrix")
        q = key + ("_grid" if bits == 8 else "_stream")
        m = key + "_mult"
        entries.append((positions[q], positions[m], zone, bits))
        codes = (
            fields[q].flatten().view(np.uint8)
            if bits == 8
            else unpack(fields[q], size, bits)
        )
        indices.append(codes)
        scales.append(fields[m].flatten().view(np.uint8))
    if len(entries) != 63:
        raise ValueError("Missing weights")
    rows, other = shape_info(header, entries)
    side = {k: fields[k].tobytes() for k in other}
    return raw, entries, rows, side, np.concatenate(scales), np.concatenate(indices)


def provenance():
    return {
        "original": verify_bundle(NAME, OUT),
        "source": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "mirror_stream",
                "mirror_codec",
                "stream_decode",
                "stream_fit",
                "ans_decoder",
                "ans_fit",
            )
        },
    }


def encode(labels):
    info = provenance()
    for label in labels:
        key = variants()[label]
        folder = OUT / NAME / "weights" / label
        target = DEST / label
        if (target / "spec.json").exists():
            checked(label, info)
            continue
        prepared = inputs(folder)
        sizes, blobs = {}, {}
        original = sum(map(len, prepared[0].values()))
        for mode, params in OPTIONS.items():
            if params[2]:
                continue
            blob, cost = stream(prepared, mode)
            if recover(blob) != prepared[0] or cost["total"] != len(blob):
                raise ValueError("Stream differs from original weights")
            sizes[mode] = cost
            blobs[mode] = blob
        method = min(blobs, key=lambda k: len(blobs[k]))
        result = blobs[method]
        if (
            label == "qa_t"
            and result != (ROOT.parent / "stream/w3338/model.qms").read_bytes()
        ):
            raise ValueError("Different T3 control")
        exercise(result)
        spec = {
            "identity": info,
            "key": key,
            "name": label,
            "bytes": len(result),
            "original": original,
            "modes": sizes,
            "choice": method,
            "sha256": hashlib.sha256(result).hexdigest(),
        }
        DEST.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=DEST) as tmp:
            d = Path(tmp) / "data"
            d.mkdir()
            (d / "model.qms").write_bytes(result)
            receipt(d / "spec.json", spec)
            d.rename(target)
        print(
            label,
            original,
            method,
            len(result),
            {k: r["total"] for k, r in sizes.items()},
            flush=True,
        )


def checked(label, info):
    folder = OUT / NAME / "weights" / label
    target = DEST / label
    spec = read(target / "spec.json")
    model = (target / "model.qms").read_bytes()
    raw = read_model(folder)
    if (
        spec["identity"] != info
        or spec["key"] != variants()[label]
        or spec["name"] != label
        or spec["bytes"] != len(model)
        or spec["original"] != sum(map(len, raw.values()))
        or spec["sha256"] != hashlib.sha256(model).hexdigest()
        or recover(model) != raw
        or spec["modes"][spec["choice"]]["total"] != len(model)
        or min(t["total"] for t in spec["modes"].values()) != len(model)
    ):
        raise ValueError(("Changed stream", label))
    return spec


def inventory():
    info = provenance()
    return {label: checked(label, info) for label in variants()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", nargs="*")
    args = p.parse_args()
    if set(args.labels) - set(variants()):
        p.error("Unknown model")
    encode(args.labels or variants())
