"""Reproducible assembly of four fixed policies. Never mix widths inside a region."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from bitstorage import SD4_TAG, TABLE_TAG, decode_groups, load_fields
from region_layout import BITS, REGIONS, Factory, read, source, write

from .data import digest, study


def policy(tag, key):
    choices = key.split("_")
    if any(not m.isalnum() or not m.isascii() or len(m) > 12 for m in choices):
        raise ValueError(key)
    return dict(zip(REGIONS[tag], choices, strict=True))


def label(tag, choices):
    return "_".join(choices[z] for z in REGIONS[tag])


def blocks(arrays):
    d = defaultdict(dict)
    for name, value in arrays.items():
        if name == "e1_packed":
            d["e1"]["packed"] = value
            continue
        key, suffix = name.split("_", 1)
        d[key][suffix] = value
    return dict(d)


def flatten(data):
    return {k + "_" + s: v for k in sorted(data) for s, v in sorted(data[k].items())}


def validate(fields, depth, shape):
    if any(x.dtype not in (np.int8, np.int16) for x in fields.values()):
        raise TypeError("Noninteger data")
    codec = int(fields["codec"].item()) if "codec" in fields else 8
    if codec not in (depth, TABLE_TAG + depth) and not (
        codec == SD4_TAG and depth == 4
    ):
        raise ValueError(("codec", codec, depth))
    if "levels" in fields or "bits" in fields:
        raise ValueError("No adaptive width within a zone")
    obj = decode_groups(fields, math.prod(shape))
    if set(obj) != {"mult", "grid", "tail", "shift"} or obj["tail"].size:
        raise ValueError("Unexpected weight metadata")
    if (
        np.any(obj["grid"] == -128)
        or not obj["mult"].all()
        or np.any(obj["mult"] == -128)
    ):
        raise ValueError("Reserved code")
    return obj


class Bank:
    minimum_bits = 3

    def __init__(self, tag):
        self.tag = tag
        self.root = study(tag)
        self.store = self.root / "bank"
        self.store.mkdir(exist_ok=True, parents=True)
        self.origin = Factory(tag)
        self.header = self.origin.header
        self.counts = self.origin.counts
        self.cache = {"w8": blocks(self.origin.values["w8"])}
        self.meta = {}
        self.hashes = {"w8": self.header["payload_sha256"]}
        self.entries = {e["key"]: e for e in self.header["entries"]}
        self.owners = self.origin.zones
        self.matrices = {k: z for k, z in self.origin.zone_ids.items() if z is not None}
        self.names = {e["name"]: e["key"] for e in self.entries.values()}

    def info(self, m):
        if m not in self.meta:
            if m in BITS:
                self.meta[m] = {
                    "id": m,
                    "bits": BITS[m],
                    "regions": list(REGIONS[self.tag]),
                    "sha256": self.hashes["w8"]
                    if m == "w8"
                    else self.origin.meta["sha256"][m],
                }
            else:
                ref = read(self.store / m / "spec.json")
                if (
                    ref["id"] != m
                    or ref["base_sha256"] != self.hashes["w8"]
                    or ref["tag"] != self.tag
                ):
                    raise ValueError(m)
                self.meta[m] = ref
        return self.meta[m]

    def data(self, m):
        if m not in self.cache:
            meta = self.info(m)
            if m in BITS:
                self.origin.arrays(dict.fromkeys(REGIONS[self.tag], m))
                a = self.origin.values[m]
            else:
                path = self.store / m / "ints.npz"
                if digest(path) != meta["sha256"]:
                    raise ValueError("Corrupt bank " + m)
                with np.load(path, allow_pickle=False) as f:
                    a = dict(f)
            obj = blocks(a)
            if set(obj) - set(self.owners):
                raise ValueError("Orphaned field")
            self.cache[m] = obj
            self.hashes[m] = meta["sha256"]
        return self.cache[m]

    def save(self, m, bits, values, recipe, stats, regions=None):
        if (
            not m.isascii()
            or not m.isalnum()
            or m in BITS
            or len(m) > 12
            or not self.minimum_bits <= bits <= 8
        ):
            raise ValueError(m)
        target = self.store / m
        if target.exists():
            raise FileExistsError(target)
        use = list(regions or REGIONS[self.tag])
        desired = {k for k, z in self.matrices.items() if z in use}
        if (
            not desired
            or set(use) - set(REGIONS[self.tag])
            or not desired.issubset(values)
            or any(self.owners[k] not in use for k in values)
        ):
            raise ValueError(("Invalid membership", m, desired - set(values)))
        books = {}
        for k in desired:
            validate(values[k], bits, self.entries[k]["shape"])
            v = values[k]
            # One alphabet shared throughout each zone, or the ordinary signed grid.
            table = (
                v["alphabet"].tolist()
                if "alphabet" in v
                else (int(v["codec"].item()) if "codec" in v else 8)
            )
            z = self.matrices[k]
            if books.setdefault(z, table) != table:
                raise ValueError(("Multiple codebooks", z))
        raw = flatten(values)
        if any(v.dtype not in (np.int8, np.int16) for v in raw.values()):
            raise ValueError("Storage type")
        with TemporaryDirectory(dir=self.store) as temp:
            dest = Path(temp) / "pack"
            dest.mkdir()
            np.savez(dest / "ints.npz", **raw)
            spec = {
                "id": m,
                "tag": self.tag,
                "regions": use,
                "bits": bits,
                "recipe": recipe,
                "base_sha256": self.hashes["w8"],
                "sha256": digest(dest / "ints.npz"),
                "codebook": books,
            }
            write(dest / "spec.json", spec)
            write(dest / "diagnostics.json", stats)
            dest.rename(target)
        return spec

    def components(self, key):
        cfg = policy(self.tag, key)
        for z, m in cfg.items():
            if z not in self.info(m)["regions"]:
                raise ValueError((z, m))
            self.data(m)
        result = dict(self.cache["w8"])
        for k, z in self.owners.items():
            m = cfg[z]
            row = self.cache[m].get(k)
            if row is not None:
                result[k] = row
            elif k in self.matrices:
                raise ValueError(("Missing weight", k, m))
        return result

    def export(self, key, dest, override=None):
        cfg = policy(self.tag, key)
        parts = self.components(key)
        if override:
            if set(override) - set(self.owners):
                raise ValueError("Unknown override")
            parts.update(override)
        arrays = flatten(parts)
        if any(v.dtype not in (np.int8, np.int16) for v in arrays.values()):
            raise TypeError("Only signed fixed-width data")
        header = dict(
            self.header,
            region_policy=cfg,
            arrays=[[k, v.dtype.str, list(v.shape)] for k, v in arrays.items()],
        )
        if dest.exists():
            raise FileExistsError(dest)
        dest.mkdir(parents=True)
        sha = hashlib.sha256()
        with (dest / "weights.bin").open("xb") as file:
            for v in arrays.values():
                raw = v.tobytes()
                sha.update(raw)
                file.write(raw)
        header["payload_sha256"] = sha.hexdigest()
        for f, h in header.get("table_checksums", {}).items():
            copyfile(source(self.tag) / f, dest / f)
            if digest(dest / f) != h:
                raise ValueError("Table mismatch")
        (dest / "index.json").write_text(
            json.dumps(header, separators=(",", ":"), allow_nan=False)
        )
        mean = sum(n * self.info(cfg[z])["bits"] for z, n in self.counts.items()) / sum(
            self.counts.values()
        )
        return {
            "model": self.tag,
            "key": key,
            "policy": cfg,
            "model_bytes": sum(f.stat().st_size for f in dest.iterdir()),
            "matrix_mean_bits": mean,
            "payload_sha256": sha.hexdigest(),
            "bank_hashes": {m: self.hashes[m] for m in sorted(set(cfg.values()))},
        }

    def verify_file(self, key, folder):
        header = read(folder / "index.json")
        if header["region_policy"] != policy(self.tag, key):
            raise ValueError("Policy changed")
        stored = load_fields(folder, header)
        expected = flatten(self.components(key))
        if set(stored) != set(expected) or any(
            not np.array_equal(stored[k], v) for k, v in expected.items()
        ):
            raise ValueError("Archive differs from fitted weights")


class Costs:
    """Exact changes in binary payload and compact JSON array descriptors."""

    def __init__(self, bank, base):
        self.bank = bank
        self.base = base
        self.parts = {}

    def part(self, z, m):
        if (z, m) in self.parts:
            return self.parts[z, m]
        sums = len(m)
        source = self.bank.data(m)
        for k, region in self.bank.owners.items():
            if z != region:
                continue
            for suffix, v in source.get(k, self.bank.data("w8")[k]).items():
                item = [k + "_" + suffix, v.dtype.str, list(v.shape)]
                sums += v.nbytes + len(json.dumps(item, separators=(",", ":"))) + 1
        self.parts[z, m] = sums
        return sums

    def __call__(self, key):
        return self.base + sum(
            self.part(z, m) - self.part(z, "w8")
            for z, m in policy(self.bank.tag, key).items()
        )
