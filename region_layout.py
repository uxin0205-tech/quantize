"""Four weight policies per network, with deterministic integer-only assembly."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from bitstorage import SD4_TAG, decode_groups, load_fields

ROOT = Path(__file__).resolve().parent
BASE = {"s16": "data8", "m04": "clean_data"}
REGIONS = {
    "s16": ("backbone", "neck", "detect", "pose"),
    "m04": ("backbone", "ss2d", "transformer", "readout"),
}
BITS = {
    "w8": 8,
    "w7": 7,
    "w6": 6,
    "w5": 5,
    "w4": 4,
    "lsq5": 5,
    "lsq4": 4,
    "sd4": 4,
    "lssd4": 4,
    "exact": 2,
    "paper": 2,
    "filter": 2,
}
METHODS = tuple(BITS)[1:]
CORRELATED = ("c4", "c5", "c6")
BITS.update({k: int(k[-1]) for k in CORRELATED})


def source(tag):
    return ROOT / "runs" / tag / ("packed_" + BASE[tag])


def home(tag):
    return ROOT / "runs" / tag / "regions"


def read(file):
    return json.loads(file.read_text())


def write(file, data):
    with file.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def region(tag, e):
    """Assign every matrix, including directional projections, exactly once."""
    name = e["name"]
    if (
        e["kind"] != "parameter"
        or len(e["shape"]) < 2
        or not name.endswith((".weight", ".x_proj_weight", ".dt_projs_weight"))
    ):
        return None
    if tag == "s16":
        if not name.startswith("graph.model."):
            raise ValueError(name)
        level = int(name.split(".")[2])
        if 0 <= level <= 10:
            return "backbone"
        if 11 <= level <= 22:
            return "neck"
        for head in ("detect", "pose"):
            if name.startswith("graph.model.23." + head + "_head."):
                return head
    elif tag == "m04":
        if ".backbone." in name:
            return (
                "ss2d" if ".op." in name and ".op.deploy." not in name else "backbone"
            )
        if ".head.tokenpose." in name:
            return "transformer"
        if name.startswith(("model.model.reader.", "model.student.", "model.project_")):
            return "readout"
    raise ValueError(name)


def inventory(tag):
    parent = read(source(tag) / "index.json")
    entries = parent["entries"]
    names = {e["name"]: e["key"] for e in entries}
    regions = {}
    counts = Counter()
    for e in entries:
        zone = region(tag, e)
        if zone is None:
            continue
        regions[e["key"]] = zone
        counts[zone] += math.prod(e["shape"])
        if e["name"].endswith(".weight"):
            b = names.get(e["name"][:-6] + "bias")
            if b:
                regions[b] = zone
    if set(counts) != set(REGIONS[tag]) or len(names) != len(entries):
        raise ValueError(counts)
    return parent, regions, counts


def key_of(tag, policy):
    if set(policy) != set(REGIONS[tag]) or any(k not in BITS for k in policy.values()):
        raise ValueError(policy)
    return "_".join(policy[k] for k in REGIONS[tag])


def policy_of(tag, key):
    policy = dict(zip(REGIONS[tag], key.split("_"), strict=True))
    if key_of(tag, policy) != key:
        raise ValueError(key)
    return policy


class Factory:
    def __init__(self, tag):
        self.tag = tag
        self.header, self.zones, self.counts = inventory(tag)
        self.bank = home(tag) / "bank"
        self.meta = read(self.bank / "bank.json")
        self.meta["sha256"] = dict(self.meta["sha256"])
        if (self.bank.parent / "correlated" / "bank.json").is_file():
            extra = read(self.bank.parent / "correlated" / "bank.json")
            if (
                extra["base_sha256"] != self.meta["base_sha256"]
                or extra["calibration"] != self.meta["calibration"]
                or set(extra["sha256"]) != set(CORRELATED)
            ):
                raise ValueError("Invalid correlation bank")
            self.meta["sha256"].update(extra["sha256"])
        if self.header["payload_sha256"] != self.meta["base_sha256"]:
            raise ValueError("W8 mismatch")
        self.values = {"w8": load_fields(source(tag), self.header)}
        self.zone_ids = {e["key"]: region(tag, e) for e in self.header["entries"]}

    def arrays(self, policy):
        tag = self.tag
        key_of(tag, policy)
        for method in sorted(set(policy.values()) - set(self.values)):
            folder = (
                self.bank.parent / "correlated" if method in CORRELATED else self.bank
            )
            path = folder / (method + ".npz")
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != self.meta["sha256"][method]
            ):
                raise ValueError(f"Bank checksum error at {method}")
            with np.load(path, allow_pickle=False) as data:
                self.values[method] = dict(data)
        selected = dict(self.values["w8"])
        for method in sorted(set(policy.values()) - {"w8"}):
            repl = {
                k: v
                for k, v in self.values[method].items()
                if policy[self.zones[k.split("_", 1)[0]]] == method
            }
            keys = {k.split("_", 1)[0] for k in repl}
            selected = {
                k: v for k, v in selected.items() if k.split("_", 1)[0] not in keys
            }
            selected.update(repl)
        for code, zone in self.zone_ids.items():
            if not zone:
                continue
            method = policy[zone]
            if method == "w8":
                continue
            expected = SD4_TAG if method in ("sd4", "lssd4") else BITS[method]
            if int(selected[code + "_codec"].item()) != expected:
                raise ValueError((code, zone, method))
        return selected

    def materialize(self, policy, dest):
        """Only complete archives are published. Byte count includes header and LUTs."""
        tag = self.tag
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.arrays(policy)
        if any(v.dtype not in (np.int8, np.int16) for v in arrays.values()):
            raise ValueError("Only byte and short are allowed")
        header = dict(
            self.header,
            region_policy=policy,
            arrays=[[k, v.dtype.str, list(v.shape)] for k, v in arrays.items()],
        )
        with TemporaryDirectory(dir=dest.parent) as tmp:
            folder = Path(tmp) / "model"
            folder.mkdir()
            digest = hashlib.sha256()
            with (folder / "weights.bin").open("xb") as out:
                for a in arrays.values():
                    b = a.tobytes()
                    digest.update(b)
                    out.write(b)
            header["payload_sha256"] = digest.hexdigest()
            for f in self.header.get("table_checksums", {}):
                copyfile(source(tag) / f, folder / f)
            (folder / "index.json").write_text(
                json.dumps(header, separators=(",", ":"), allow_nan=False)
            )
            size = sum(p.stat().st_size for p in folder.iterdir())
            if dest.exists():
                raise FileExistsError(dest)
            folder.rename(dest)
        mat = sum(self.counts.values())
        return {
            "policy": policy,
            "model_bytes": size,
            "matrix_count": mat,
            "matrix_mean_bits": sum(n * BITS[policy[z]] for z, n in self.counts.items())
            / mat,
            "payload_sha256": header["payload_sha256"],
        }


def check_field(fields, shape, code):
    recovered = decode_groups(fields, math.prod(shape))["grid"]
    if not np.array_equal(recovered, code):
        raise ValueError("Bit packing changed a weight")
