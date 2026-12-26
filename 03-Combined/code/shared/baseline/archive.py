"""Read integer-only parameter packs. Floating reconstruction is a calibration oracle only."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from pack_model import (
    HERE,
    ROOT,
    check_nested,
    collect,
    fold_norms,
    materialize_m04,
    release,
)

__all__ = [
    "HERE",
    "collect",
    "fold_norms",
    "install",
    "model",
    "read_pack",
    "reconstruct",
    "setup_env",
]


def read_pack(folder, tag, digest):
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_text())
    if index["model"] != tag or index["release_or_addon_sha256"] != digest:
        raise ValueError("The archive and model do not match")
    path = folder / "parameters.npz"
    with np.load(path, allow_pickle=False) as files:
        arrays = dict(files)
    if any(v.dtype not in (np.dtype("i1"), np.dtype("<i2")) for v in arrays.values()):
        raise TypeError("Deployment tensor is not INT8 or INT16")
    records = {}
    for entry in index["entries"]:
        prefix = entry["key"] + "_"
        key = (entry["kind"], entry["name"])
        if key in records:
            raise ValueError(f"Duplicate {key}")
        fields = {k[len(prefix) :]: arrays[k] for k in arrays if k.startswith(prefix)}
        records[key] = (tuple(entry["shape"]), fields)
    return records, arrays.get("e1_packed")


def reconstruct(data, shape):
    if "fixed" in data:
        return np.ldexp(
            data["fixed"].astype(np.float32), -int(data["shift"][0])
        ).reshape(shape)
    if "grid" in data:
        from weight_grid import numerators

        q, shift = numerators(data)
        return np.ldexp(q.astype(np.float32), -shift).reshape(shape)
    if "raw" in data:
        return data["raw"].reshape(shape)
    for field, offset in (("u8", 128), ("u16", 32768)):
        if field in data:
            return (data[field].astype(np.int32) + offset).reshape(shape)
    flags = data["mult"].astype(np.int32)
    if np.any(flags == 0):
        raise ValueError("Zero scale")
    size = data["q8"].shape[1]
    out = np.empty((len(flags), size), np.float32)
    for bits, mask, shift in zip(
        (8, 16), (flags > 0, flags < 0), data["shift"], strict=True
    ):
        q = data[f"q{bits}"]
        if len(q) != int(mask.sum()):
            raise ValueError("Invalid row count")
        out[mask] = np.ldexp(
            q.astype(np.float32) * np.abs(flags[mask, None]).astype(np.float32),
            -int(shift),
        )
    return out.reshape(shape)


def setup_env(tag):
    if tag == "s16":
        sys.path.insert(0, str(ROOT / "yolo_part/p5_pose"))
        import shared

        shared.cv2.setNumThreads(1)
    else:
        sys.path.insert(0, str(ROOT / "mamba_part"))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def install(net, tag, digest, folder, include_rom=True):
    """Copy decoded codes into an offline, non-serialized GPU graph for task scoring."""
    index = json.loads((Path(folder) / "index.json").read_text())
    if tag == "m04":
        if index.get("format") != 2:
            raise ValueError("Retired M04 pack with untracked projection caches")
        materialize_m04(net)
    if index.get("folded_bn") and fold_norms(net) != index["folded_bn"]:
        raise ValueError("Fold count mismatch")
    records, packed = read_pack(folder, tag, digest)
    ignored = set()
    if tag == "m04":
        from scan_study.portable import blocks

        from e1_decode import decode

        tables = [op._transition_nodes for op in blocks(net.model).values()]
        ignored.update(id(t) for t in tables)
        if packed is None:
            raise ValueError("Missing E-1")
        if include_rom:
            for target, table in zip(
                tables, decode(torch.from_numpy(packed).cuda()), strict=True
            ):
                target.copy_((table.int() + 16384).float() / 32768)
        net.model._joint_key = None
    for kind, name, tensor in collect(net, tag):
        if id(tensor) in ignored:
            continue
        shape, fields = records.pop((kind, name))
        if tuple(tensor.shape) != shape:
            raise ValueError(name)
        decoded = reconstruct(fields, shape)
        if (
            tag == "s16"
            and name.endswith(".stride")
            and decoded.tolist() != [8, 16, 32]
        ):
            raise ValueError(f"Invalid detector geometry at {name}")
        if not np.isfinite(decoded).all():
            raise ValueError(name)
        if not tensor.is_floating_point() and not np.array_equal(
            tensor.cpu().numpy(), decoded
        ):
            raise ValueError(f"Integer field changed at {name}")
        tensor.copy_(torch.from_numpy(np.asarray(decoded)))
    if records:
        raise ValueError(f"Unconsumed keys {list(records)[:3]}")
    check_nested(net, tag)
    return net


def model(tag, folder=None, include_rom=True):
    net, digest, _ = release(tag)
    if folder:
        install(net, tag, digest, folder, include_rom)
    return net
