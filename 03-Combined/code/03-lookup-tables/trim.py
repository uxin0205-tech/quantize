"""Strip the unused 79 person classifier rows before loading the integer model."""

import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from adaptive.stream_decode import header_of
from bitstorage import SD4, SD4_TAG, TABLE_TAG, decode_groups, load_fields, pack
from integer_ops import fixed

from .protocol import SOURCE, sha

EXPECTED = {
    f"graph.model.23.detect_head.one2one_cv3.{i}.2.{k}"
    for i in range(3)
    for k in ("weight", "bias")
}


def cut(entry, fields):
    shape = entry["shape"]
    if shape not in ([80, 256, 1, 1], [80]):
        raise ValueError("Unexpected classifier shape")
    n = math.prod(shape)
    size = n // 80
    before = decode_groups(fields, n)
    old, f0 = fixed(before, shape)
    groups = 1 if size == 1 else size // before["grid"].shape[1]
    row = {}
    for k, arr in fields.items():
        if k == "grid":
            arr = arr[:groups, : min(size, arr.shape[1])]
        elif k == "mult":
            arr = arr[:groups]
        elif k == "stream":
            if arr.size % 80 or size != 256:
                raise ValueError("Row boundary does not align to a byte")
            arr = arr.reshape(-1)[: arr.size // 80]
        elif k not in ("codec", "shift", "alphabet"):
            raise ValueError("Review packing for " + k)
        row[k] = np.ascontiguousarray(arr)
    entry["shape"] = [1, *shape[1:]]
    new, f1 = fixed(decode_groups(row, size), entry["shape"])
    if f0 != f1 or not np.array_equal(old[:1], new):
        raise ValueError("Person projection changed")
    return row


def sd4_fields(fields, size):
    """Represent both SD4 zero codes exactly using the resident table codec."""
    grid = decode_groups(fields, size)["grid"]
    book = np.array(sorted(set(SD4) | {-127}), dtype=np.int8)
    codes = np.searchsorted(book, grid).astype(np.int8)
    normalized = dict(
        fields,
        alphabet=book,
        codec=np.array([TABLE_TAG + 4], dtype=np.int8),
        stream=pack(codes, 4),
    )
    if not np.array_equal(decode_groups(normalized, size)["grid"], grid):
        raise ValueError("Non-equivalent SD4 lookup table")
    return normalized


def trim(source, dest):
    head = header_of((source / "index.json").read_bytes())
    if head["model"] != "s16" or head["release_or_addon_sha256"] != SOURCE["s16"][1]:
        raise ValueError("Wrong S16 checkpoint")
    old = load_fields(source, head)
    idx = copy.deepcopy(head)
    arrays = dict(old)
    modified = set()
    for e in idx["entries"]:
        # SD4 has two zero bit patterns. Convert them to a strictly ordered
        # 16-entry table for the resident decoder, without changing any value.
        p = e["key"] + "_"
        if p + "codec" in arrays and int(arrays[p + "codec"].item()) == SD4_TAG:
            fields = {k[len(p) :]: v for k, v in arrays.items() if k.startswith(p)}
            size = math.prod(e["shape"])
            normalized = sd4_fields(fields, size)
            arrays.update({p + k: v for k, v in normalized.items()})
        if e["name"] not in EXPECTED:
            continue
        modified.add(e["name"])
        prefix = e["key"] + "_"
        fields = {
            k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)
        }
        values = cut(e, fields)
        arrays.update({prefix + k: v for k, v in values.items()})
    if modified != EXPECTED or any(
        v.dtype not in (np.int8, np.int16) for v in arrays.values()
    ):
        raise ValueError("Invalid set of modified outputs")
    count = lambda index: sum(
        math.prod(e["shape"]) for e in index["entries"] if e["kind"] == "parameter"
    )
    if count(head) - count(idx) != 60909:
        raise ValueError("Unexpected folded parameter count")
    idx["arrays"] = [
        [k, arrays[k].dtype.str, list(arrays[k].shape)] for k in sorted(arrays)
    ]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as d:
        tmp = Path(d) / "model"
        tmp.mkdir()
        with (tmp / "weights.bin").open("xb") as f:
            for k, _, _ in idx["arrays"]:
                f.write(arrays[k].tobytes())
        idx["payload_sha256"] = sha(tmp / "weights.bin")
        (tmp / "index.json").write_text(
            json.dumps(idx, separators=(",", ":"), allow_nan=False)
        )
        if not dest.exists():
            tmp.rename(dest)
        if header_of((dest / "index.json").read_bytes()) != idx:
            raise ValueError("Target has a different structure")
        stored = load_fields(dest, idx)
        if stored.keys() != arrays.keys() or any(
            not np.array_equal(stored[k], v) for k, v in arrays.items()
        ):
            raise ValueError("Re-read differs from original row")
    return {
        "source_sha256": head["payload_sha256"],
        "sha256": idx["payload_sha256"],
        "folded_before": count(head),
        "folded_after": count(idx),
        "removed_parameters": 60909,
        "payload_bytes": (dest / "weights.bin").stat().st_size,
        "removed_payload_bytes": (source / "weights.bin").stat().st_size
        - (dest / "weights.bin").stat().st_size,
        "model_bytes": sum(
            (dest / f).stat().st_size for f in ("index.json", "weights.bin")
        ),
    }
