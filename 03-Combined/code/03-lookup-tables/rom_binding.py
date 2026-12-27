"""Verify the exact table values of each deployed QMS file, without GPU inference."""

import argparse
import hashlib
import importlib
import io
import json
from unittest.mock import patch

import numpy as np
import torch

from adaptive.resident_measure import standalone
from final06.anchored_table import Anchored, compact
from final06.protocol import PUB, read, sha, write
from final06.runtime import verify_tree
from research06.rom_read import HEADER, verify

from . import plan as y
from . import pose_plan as m
from .hardware.prepare import ROM


def tables(folder, profile):
    """Read only static fields. Redirect the two YOLO constructor allocations to CPU."""
    verify_tree(folder)
    spec = read(folder / "fixtures.json")
    tag = spec["tag"]
    key = spec["profiles"][profile]["weight"]
    path = folder / "models" / (key + ".qms")
    if spec["files"][key] != sha(path) or spec["profiles"][profile]["mode"] != "base":
        raise ValueError("Unexpected model identity or activation mode")
    factory = torch.tensor

    def host(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return factory(*args, **kwargs)

    with standalone(folder) as api:
        decoded = importlib.import_module("stream_decode").recover(path.read_bytes())
        files = importlib.import_module("stream_infer").ModelFiles(decoded)
        ops = importlib.import_module("integer_ops")
        with (
            patch.object(torch.Tensor, "cuda", lambda self: self),
            patch.object(torch, "tensor", host),
            api.IntegersOnly(),
        ):
            origin = ops.Origin(files, tag)
            if tag == "s16":
                s = importlib.import_module("s16_integer")
                values = {"logistic": s.sigmoid_table(), "spline": s.spline_table()}
                for k in origin.raw:
                    if ".cached_" in k or k.endswith(".endpoint_table"):
                        values[k.removeprefix("graph.model.")] = origin.constant(k, 0)
            elif tag == "m04":
                with np.load(
                    io.BytesIO(decoded["tables.npz"]), allow_pickle=False
                ) as packs:
                    sites = json.loads(decoded["sites.json"])
                    if set(sites.values()) != set(packs.files):
                        raise ValueError("Missing or unused activation table")
                    lut = {loc: torch.from_numpy(packs[loc]) for loc in packs.files}
                    values = {k: lut[loc] for k, loc in sites.items()}
                values["scan_nodes"] = origin.constant(
                    "model._softplus_nodes", 15
                ).short()
            else:
                raise ValueError(tag)
    return tag, sha(path), values


def binding(folder, profile):
    tag, digest, values = tables(folder, profile)
    layout = read(ROM / "layout.json")[tag]
    dist = (ROM / (tag + "-delta.bin")).read_bytes()
    verify(dist, layout)
    # Count one entry per shared storage object, as in research06.tables.
    canonical = {}
    aliases = {}
    for key, v in values.items():
        name = canonical.setdefault(id(v), key)
        if name != key:
            aliases[key] = name
    if {t["name"] for t in layout["tables"]} != set(canonical.values()):
        raise ValueError("Changed operator tables")
    encoded = bytearray()
    elements = 0
    diff = []
    for t in layout["tables"]:
        key = t["name"]
        v = values[key]
        if v.numel() != t["count"] or v.dtype not in (torch.int16, torch.int32):
            raise ValueError(("Unexpected table", key))
        data = v.contiguous().numpy().tobytes()
        if hashlib.sha256(data).hexdigest() != t["raw_sha256"]:
            diff.append(key)
        if t["header"]:
            result = compact(v)
            encoded += HEADER.pack(0, v.numel(), getattr(result, "shift", 0))
            if isinstance(result, Anchored):
                data = result.base.numpy().tobytes() + result.delta.numpy().tobytes()
        encoded += data
        elements += v.numel()
    return {
        "profile": profile,
        "model": tag,
        "qms": digest,
        "manifest": sha(folder / "SHA256SUMS"),
        "tables": len(canonical),
        "sites": len(values),
        "aliases": aliases,
        "entries": elements,
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "same_rom": dist == encoded,
        "different_tables": diff,
    }


def cases(group):
    if group == "reference":
        return [(PUB / "06-s16", "balanced"), (PUB / "06-m04", "w6467")]
    site = y if group == "yolo" else m
    area = y.YOLO if group == "yolo" else m.POSE
    return [
        (area / "models" / tag / "runtime", tag)
        for s in site.SEEDS
        for a in site.ARMS
        if (tag := site.name(a, s))
    ]


def inspect(group):
    results = []
    for folder, label in cases(group):
        r = binding(folder, label)
        if group != "reference":
            check = read(folder.parent / "model.json")
            if r["manifest"] != check["manifest"] or r["qms"] != check["qms"]:
                raise ValueError("Repacked model")
        print(label, r["bytes"], r["same_rom"], r["different_tables"], flush=True)
        results.append(r)
    if group == "reference" and not all(r["same_rom"] for r in results):
        raise ValueError("Reference image differs")
    write(y.OUT / "rtl" / ("binding-" + group + ".json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("reference", "yolo", "mamba"))
    inspect(parser.parse_args().group)
