"""Direct little-endian signed INT16 ROMs. No anchors, residuals or per-block metadata."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def original_bytes(words, t):
    sign = t["polarity"]
    if sign not in (-1, 1) or t["source_bits"] not in (16, 32):
        raise ValueError("Invalid width or polarity")
    vals = struct.unpack(f"<{t['count']}h", words)
    code = "h" if t["source_bits"] == 16 else "i"
    return struct.pack("<" + str(len(vals)) + code, *(sign * x for x in vals))


def load(folder, tag):
    folder = Path(folder)
    layout = read(folder / "layout.json")[tag]
    blob = (folder / f"{tag}-int16.bin").read_bytes()
    if digest(blob) != layout["sha256"]:
        raise ValueError("ROM checksum mismatch")
    cursor = 0
    source = hashlib.sha256()
    items = {}
    for t in layout["tables"]:
        name = t["name"]
        if name in items or t["offset"] != cursor or t["bytes"] != 2 * t["count"]:
            raise ValueError("Invalid direct lookup layout")
        words = blob[cursor : cursor + t["bytes"]]
        cursor += len(words)
        raw = original_bytes(words, t)
        if digest(raw) != t["raw_sha256"]:
            raise ValueError("Lookup mismatch " + name)
        source.update(raw)
        items[name] = (t, words)
    if cursor != len(blob) or source.hexdigest() != layout["raw_sha256"]:
        raise ValueError("Incomplete direct ROM")
    return items


class AttentionTable:
    """Widen only requested elements. A signed -32768 can represent an endpoint +32768."""

    def __init__(self, words, polarity):
        self.words = words
        self.polarity = polarity

    def __getitem__(self, index):
        x = self.words[index].int()
        return x if self.polarity == 1 else -x


def bind(net, folder, tag="s16"):
    import torch

    tables = load(folder, tag)
    current = (
        {"logistic": net.logistic, "spline": net.spline, **net.tables}
        if tag == "s16"
        else {**net.lut, "scan_nodes": net.sp}
    )
    # M04 references the same tensor from multiple blocks. Keep one allocation
    # per unique table in the ROM and restore the original alias relationships.
    names = {}
    for name, tensor in current.items():
        names.setdefault(id(tensor), []).append(name)
    if {group[0] for group in names.values()} != set(tables):
        raise ValueError("Unexpected unique model table names")
    for name, (t, words) in tables.items():
        old = current[name]
        v = (
            torch.frombuffer(bytearray(words), dtype=torch.int16)
            .reshape(old.shape)
            .to(old.device)
        )
        # Check every value of the live table, before replacing any lookup.
        if not torch.equal(v.int() * t["polarity"], old.int()):
            raise ValueError("Original model disagrees with signed ROM " + name)
        if t["source_bits"] == 32:
            if tag != "s16" or name not in net.tables:
                raise ValueError("Unsupported attention constants")
            net.tables[name] = AttentionTable(v, t["polarity"])
        elif tag == "s16":
            setattr(net, name, v)
        elif name == "scan_nodes":
            net.sp = v
        else:
            for alias in names[id(old)]:
                net.lut[alias] = v
    return net


def build(root):
    base = root / ".work/quantize"
    folder = base / "deploy/06-int16/rom"
    folder.mkdir(parents=True, exist_ok=True)
    schema = read(base / "deploy/06-delta/rom/layout.json")
    report = {}

    def save(name, blob):
        path = folder / name
        if path.exists():
            if path.read_bytes() != blob:
                raise ValueError("Unrelated existing file " + str(path))
        else:
            path.write_bytes(blob)

    for tag, model in schema.items():
        raw = (
            base / "runs/final06/thesis/review/02-lut/rom" / (tag + "-raw.bin")
        ).read_bytes()
        assert digest(raw) == model["raw_sha256"]
        buf = bytearray()
        tables = []
        cursor = 0
        for entry in model["tables"]:
            n, name = entry["count"], entry["name"]
            part = raw[cursor : cursor + entry["raw_bytes"]]
            cursor += len(part)
            bits = 8 * len(part) // n
            codes = struct.unpack(f"<{n}" + ("h" if bits == 16 else "i"), part)
            sign = -1 if name.endswith(".exp.endpoint_table") else 1
            words = struct.pack(f"<{n}h", *(sign * x for x in codes))
            row = dict(
                name=name,
                offset=len(buf),
                count=n,
                bytes=len(words),
                source_bits=bits,
                polarity=sign,
                minimum=min(codes),
                maximum=max(codes),
                raw_sha256=digest(part),
            )
            if (
                original_bytes(words, row) != part
                or digest(part) != entry["raw_sha256"]
            ):
                raise ValueError("Entry verification failed")
            tables.append(row)
            buf.extend(words)
        assert cursor == len(raw)
        save(tag + "-int16.bin", buf)
        report[tag] = dict(
            sha256=digest(buf), raw_sha256=digest(raw), bytes=len(buf), tables=tables
        )
    save("layout.json", (json.dumps(report, indent=2) + "\n").encode())
    assert sum(r["bytes"] for r in report.values()) == 210286
    return folder


def verify(folder):
    for tag in ("s16", "m04"):
        items = load(folder, tag)
        size = sum(len(b) for t, b in items.values())
        print(f"{tag}: {len(items)} tables, {size // 2} values, {size} B, exact")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--lookup", nargs=3, metavar=("TAG", "NAME", "INDEX"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    local = here / "layout.json"
    if args.build:
        folder = build(here.parents[2])
    else:
        folder = (
            here
            if local.is_file()
            else here.parents[2] / ".work/quantize/deploy/06-int16/rom"
        )
    verify(folder)
    if args.lookup:
        tag, name, i = args.lookup
        i = int(i)
        row, b = load(folder, tag)[name]
        if not 0 <= i < row["count"]:
            parser.error("Index out of range")
        word = struct.unpack_from("<h", b, i * 2)[0]
        print(
            f"{name}[{i}] @ {row['offset'] + i * 2} B, INT16 {word}, value {word * row['polarity']}"
        )
