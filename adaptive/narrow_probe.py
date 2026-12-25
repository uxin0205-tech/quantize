"""Eliminate graph changes as a confound, then tally actual bytes per saved feature."""

from pathlib import Path

import torch

from infer import IntegersOnly, network
from infer import digest as output_digest
from region_layout import read

from .act_study import all_regions, reference
from .data import digest, study
from .m04_data import TAG, receipt
from .narrow_codec import MODES
from .narrow_m04 import ZONES, Narrow
from .precision import scenarios
from .resident_measure import real_batch, recorded

ROOT = study(TAG) / "narrow"


def identity():
    meta, _ = reference()
    return {
        "key": meta["key"],
        "weights": meta["weights"],
        "sources": {
            name: digest(Path(__file__).with_name(name))
            for name in ("narrow_m04.py", "narrow_codec.py")
        },
    }


def compact():
    k = reference()[0]["key"]
    tag, net = network(study(TAG) / "packed" / k)
    if tag != TAG or net.unused:
        raise ValueError("Compact payload not recognized")
    return net


class Exact:
    def __init__(self, x):
        self.codes = x

    def restore(self):
        return self.codes

    def tokens(self, start, end):
        return Exact(self.codes[:, start:end])


class PassThrough(Narrow):
    def save(self, zone, key, x):
        if x.dtype != torch.int32:
            raise TypeError((zone, key, x.dtype))
        return Exact(x)


def unchanged(batch):
    a = compact()
    b = PassThrough(compact(), all_regions("wide"))
    with recorded(a) as left, recorded(b.net) as right, IntegersOnly():
        y = a(batch)
        z = b(batch)
    if (
        not torch.equal(a.counts, b.counts)
        or len(left) != 78
        or output_digest(y) != output_digest(z)
    ):
        raise ValueError(("Different exact path", a.counts, b.counts, len(left)))
    for (k, x), (j, w) in zip(left, right, strict=True):
        if j != k or x.dtype != w.dtype or not torch.equal(x, w):
            raise ValueError(("Graph changed at a matrix", k, j, x.shape, w.shape))
    return {
        "people": len(batch),
        "calls": len(left),
        "outputs": sum(x.numel() for k, x in left),
        "digest": output_digest(y),
    }


def layout(meta, k):
    rules = dict(zip(ZONES, k.split("_"), strict=True))
    zones = {}
    for zone, mode in rules.items():
        d = meta[zone]
        n = d["values"]
        g = d["blocks"]
        size = n * (1 + (mode == "wide")) + g * {"g32": 2, "wide": 1}.get(mode, 4)
        zones[zone] = {"mode": mode, "n": n, "groups": g, "bytes": size}
    count = sum(v["n"] for v in zones.values())
    size = sum(v["bytes"] for v in zones.values())
    return {
        "zones": zones,
        "values": count,
        "boundary_bytes": size,
        "mean_bits": 8 * size / count,
        "reduction_pct": 100 * (1 - size / (4 * count)),
    }


def run(x, k):
    sites = []

    def track(zone, key, orig, b):
        n = len(orig)
        if (
            orig.dtype != torch.int32
            or b.codes.dtype not in (torch.int8, torch.int16)
            or b.headers.dtype not in (torch.int8, torch.int16)
        ):
            raise TypeError((zone, key))
        sites.append(
            {
                "zone": zone,
                "key": key,
                "shape": list(orig.shape[1:]),
                "values": orig.numel() // n,
                "blocks": b.headers.shape[1],
                "bytes": b.nbytes // n,
            }
        )

    student = Narrow(compact(), k, track)
    with IntegersOnly() as guard:
        y = student(x)
    meta = {
        z: {
            field: sum(r[field] for r in sites if r["zone"] == z)
            for field in ("blocks", "values", "bytes")
        }
        for z in ZONES
    }
    plan = layout(meta, k)
    for z in ZONES:
        if meta[z]["bytes"] != plan["zones"][z]["bytes"]:
            raise ValueError("Header cost mismatch")
    rows = [{a: v for a, v in r.items() if a != "bytes"} for r in sites]
    if (
        y["xy"].dtype != torch.int16
        or y["selected"].dtype != torch.int8
        or y["score"].dtype != torch.int16
    ):
        raise TypeError("Invalid output types")
    return rows, {
        **plan,
        "scans": student.counts.tolist(),
        "ops": guard.ops,
        "types": sorted(guard.types),
        "out": output_digest(y),
    }


def verified():
    d = read(ROOT / "probe.json")
    if d["identity"] != identity() or set(d["cost"]) != set(MODES):
        raise ValueError("Probe not valid")
    return d


@torch.inference_mode()
def main():
    batch = scenarios(TAG)
    real, rgb = real_batch(TAG)
    match = [unchanged(batch), unchanged(real)]
    print(
        "Uncompressed replay",
        [(r["people"], r["calls"], r["outputs"]) for r in match],
        flush=True,
    )
    report = {}
    inventory = None
    for mode in MODES:
        rows, result = run(torch.cat([batch, real]), all_regions(mode))
        if inventory is not None and rows != inventory:
            raise ValueError("Layer boundaries differ")
        inventory = rows
        report[mode] = result
        print(
            mode,
            len(rows),
            result["values"],
            result["boundary_bytes"],
            result["mean_bits"],
            sum(p[0] for p in result["scans"]),
            flush=True,
        )
    meta = {
        z: {
            field: sum(r[field] for r in inventory if r["zone"] == z)
            for field in ("blocks", "values")
        }
        for z in ZONES
    }
    receipt(
        ROOT / "probe.json",
        {
            "identity": identity(),
            "rgb": rgb,
            "replay": match,
            "cost": report,
            "inventory": inventory,
            "counts": meta,
        },
    )


if __name__ == "__main__":
    main()
