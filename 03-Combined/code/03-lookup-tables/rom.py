"""Build and replay fixed-layout ROM images. The decoder only knows the raw model schema."""

import importlib
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from adaptive.resident_measure import standalone
from final06.anchored_table import Anchored
from final06.protocol import PUB, read, sha, write
from final06.runtime import verify_tree

from .tables import MODEL, MODES, ROOT, Bounded, reduce_table

HEADER = struct.Struct("<HHB3x")


def pack_table(t, mode, eligible):
    if not eligible or mode == "raw":
        return t.cpu().numpy().tobytes()
    alt = reduce_table(t, mode)
    offset = 0
    if isinstance(alt, Bounded):
        offset = alt.start
        alt = alt.values
    if isinstance(alt, Anchored):
        header = HEADER.pack(offset, alt.numel(), alt.shift)
        return (
            header
            + alt.base.cpu().numpy().tobytes()
            + alt.delta.cpu().numpy().tobytes()
        )
    return HEADER.pack(offset, alt.numel(), 0) + alt.cpu().numpy().tobytes()


def verify(path, expected, mode):
    with path.open("rb") as f:
        for name, t, eligible in expected:
            if not eligible or mode == "raw":
                if f.read(t.nbytes) != t.tobytes():
                    raise ValueError(name)
                continue
            start, n, shift = HEADER.unpack(f.read(HEADER.size))
            if not n or n + start > t.size:
                raise ValueError(name)
            idx = np.clip(np.arange(t.size) - start, 0, n - 1)
            if shift:
                count = (n + (1 << shift) - 1) >> shift
                bases = np.frombuffer(f.read(2 * count), dtype="<i2")
                residual = np.frombuffer(f.read(n), dtype="i1")
                decoded = bases[idx >> shift].astype(np.int32) + residual[idx]
            else:
                decoded = np.frombuffer(f.read(2 * n), dtype="<i2")[idx]
            np.testing.assert_array_equal(decoded, t)
        if f.read():
            raise ValueError("Trailing bytes")


@torch.inference_mode()
def build(tag):
    if sys.byteorder != "little":
        raise ValueError("Little endian required")
    if torch.cuda.mem_get_info()[0] < 20992 * 2**20:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(
        1024 * 2**20 / torch.cuda.mem_get_info()[1]
    )
    root = PUB / ("06-" + tag)
    verify_tree(root)
    audit = read(ROOT / (tag + ".json"))
    label = MODEL[tag]
    spec = read(root / "fixtures.json")
    if audit["qms"] != sha(
        root / "models" / (spec["profiles"][label]["weight"] + ".qms")
    ):
        raise ValueError(tag)
    dest = ROOT / "rom"
    dest.mkdir(exist_ok=True)
    with standalone(root):
        net = importlib.import_module("stream_infer").load_model(label, root)
        items = (
            {"logistic": net.logistic, "spline": net.spline, **net.tables}
            if tag == "s16"
            else {**net.lut, "scan_nodes": net.sp}
        )
        entries = audit["modes"]["raw"]["tables"]
        original = [
            (r["name"], items[r["name"]].cpu().numpy(), r["eligible"]) for r in entries
        ]
        result = {}
        for mode in MODES:
            data = [pack_table(items[k], mode, eligible) for k, _, eligible in original]
            path = dest / f"{tag}-{mode}.bin"
            blob = b"".join(data)
            if path.exists() and path.read_bytes() != blob:
                raise ValueError("Different ROM")
            path.write_bytes(blob)
            verify(path, original, mode)
            record = audit["modes"][mode]
            if (
                path.stat().st_size
                != record["payload"] + record["extra_header_estimate"]
            ):
                raise ValueError("ROM accounting mismatch")
            result[mode] = {
                "bytes": path.stat().st_size,
                "sha256": sha(path),
                "table_bytes": [len(d) for d in data],
                "blocks": {
                    str(b): sum(-(-len(d) // b) * b for d in data)
                    for b in (256, 1024, 4096, 65536)
                },
            }
            print(tag, mode, result[mode]["bytes"], flush=True)
        write(
            dest / (tag + ".json"),
            {
                "model": audit["qms"],
                "data": result,
                "source": sha(Path(__file__)),
                "verified_entries": sum(t.size for _, t, e in original if e),
                "peak_reserved": torch.cuda.max_memory_reserved(),
            },
        )


if __name__ == "__main__":
    build(sys.argv[1])
