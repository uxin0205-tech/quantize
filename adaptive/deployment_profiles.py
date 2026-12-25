"""Identify each shipped M04 runtime, including equivalent profiles in different bundles."""

from dataclasses import dataclass
from functools import cache
from math import prod

from region_layout import REGIONS, read, region

from .ans_fit import cases
from .combined_data import A8, MAIN, metadata, paths
from .data import digest
from .levels_data import labels as levels
from .m04_data import TAG
from .package import verify_bundle
from .resident_build import OUT
from .routing_data import labels as routing
from .scale6_design import labels as scales
from .six_select import labels as six
from .switch_data import labels as switches
from .twin_data import labels as twins
from .two_data import labels as twos

BRANCH = {
    "resident": "resident",
    "inputs": "resident",
    "two-bit": "two_bit",
    "scale6": "scale6",
    "narrow": "narrow",
    "twin": "twin",
    "routing": "routing",
    "levels": "levels",
    "switch": "switch",
    "six": "six",
    "combined": "combined",
}
SOURCES = {
    "resident": "transfer_",
    "inputs": "secondary/",
    "two-bit": "low_transfer/",
    "scale6": "low_transfer/",
    "narrow": "extension/",
    "twin": "extension/",
    "combined": "combined/transfer/",
    "routing": "routing/transfer/",
    "levels": "levels/transfer/",
    "switch": "switch/transfer/",
    "six": "six/transfer/",
}
PROGRAM = {
    "inputs": "activation_infer.py",
    "narrow": "narrow_infer.py",
    "combined": "combined_infer.py",
}


@cache
def verify_single(package):
    return verify_bundle(package, OUT)


@cache
def inspect(path):
    """Infer widths from stream byte counts without using recipe names."""
    d = read(path / "index.json")
    arrays = {key: prod(s) for key, _, s in d["arrays"]}
    counts = {z: set() for z in REGIONS[TAG]}
    names = []
    for e in d["entries"]:
        z = region(TAG, e)
        if z is None:
            continue
        k = e["key"]
        n = prod(e["shape"])
        if k + "_stream" in arrays:
            size = arrays[k + "_stream"]
            bits = (size * 8) // n
            if (bits * n + 7) // 8 != size or bits not in (2, 3, 4, 5, 6, 7):
                raise ValueError(("Invalid weight stream", path, k))
        elif arrays[k + "_grid"] == n:
            bits = 8
        else:
            raise ValueError(("Invalid uncompressed matrix", k))
        counts[z].add(bits)
        names.append(k)
    if (
        len(names) != 63
        or any(len(s) != 1 for s in counts.values())
        or set(d["region_policy"]) != set(counts)
    ):
        raise ValueError(("Expected four homogeneous regions", path))
    weights = "_".join(d["region_policy"][z] for z in counts)
    fields = {
        f.name: f.stat().st_size for f in path.iterdir() if f.name != "fixture.json"
    }
    codec = "rANS" if "weights.ans" in fields else "packed"
    file = "weights.ans" if codec == "rANS" else "weights.bin"
    if set(fields) != {file, "index.json", "sites.json", "tables.npz"}:
        raise ValueError("Unknown auxiliary field")
    if file == "weights.bin" and digest(path / file) != d["payload_sha256"]:
        raise ValueError("Altered bitstream")
    return {
        "weight": weights,
        "widths": "".join(str(next(iter(s))) for s in counts.values()),
        "storage": codec,
        "bytes": sum(fields.values()),
        "payload": d["payload_sha256"],
    }


@dataclass(frozen=True)
class Profile:
    group: str
    name: str
    model: str
    source: str
    formal: tuple
    config: dict
    inputs: str
    features: str | None
    operand: int
    boundary: int

    @property
    def id(self):
        return self.group + "/" + self.name

    @property
    def package(self):
        return "m04-" + ("resident" if self.group == "inputs" else self.group)

    @property
    def branch(self):
        return MAIN / BRANCH[self.group]

    @property
    def test(self):
        return MAIN / (SOURCES[self.group] + "test")

    @property
    def timing(self):
        if self.group == "inputs":
            return "inputs_" + self.name + "_packed"
        if self.group in ("narrow", "combined"):
            return self.name
        return self.name + "_packed"

    def describe(self):
        path = "release_adaptive/" + self.package + "/"
        prog = PROGRAM.get(self.group, "infer.py")
        switch = (
            "--profile " + self.name
            if self.group in PROGRAM
            else "--weights " + path + "weights/" + self.model
        )
        if not (OUT / self.package / prog).is_file():
            raise ValueError("Missing entry point")
        return {
            "id": self.id,
            "group": self.group,
            "name": self.name,
            "package": self.package,
            **self.config,
            "inputs": self.inputs,
            "features": self.features or "int32",
            "operand": self.operand,
            "boundary": self.boundary,
            "command": "python -B " + path + prog + " " + switch + " --verify",
        }


def plans(available=False):
    c = cases(TAG)
    baseline = metadata("w5447_base")
    for group, directory in BRANCH.items():
        package = "m04-" + ("resident" if group == "inputs" else group)
        folder = OUT / package
        if available and not folder.exists():
            continue
        verify_single(package)
        group_root = MAIN / directory
        if group == "resident":
            settings = c
        elif group in PROGRAM:
            settings = read(folder / "profiles.json")["settings"]
        else:
            settings = {
                "two-bit": twos,
                "scale6": scales,
                "twin": twins,
                "routing": routing,
                "levels": levels,
                "switch": switches,
                "six": six,
            }[group]()
        if group not in PROGRAM and set(settings) != {
            x.name for x in (folder / "weights").iterdir()
        }:
            raise ValueError(("Profiles changed", group))
        for name, v in settings.items():
            cfg = baseline.copy()
            if group in ("inputs", "narrow"):
                model = "compact"
                source = name
                if group == "inputs":
                    cfg.update(inputs=v["key"], input_bytes=v["operand_bytes"])
                    ref = (
                        (MAIN / "activation", v["key"])
                        if v["key"] != A8
                        else (MAIN, c["compact"])
                    )
                else:
                    cfg.update(
                        features=None if name == "compact" else v["key"],
                        boundary_bytes=v["bytes"],
                    )
                    ref = (
                        (group_root, v["key"])
                        if name != "compact"
                        else (MAIN, c["compact"])
                    )
            elif group == "combined":
                cfg = v
                model = v["weight"]
                source = name
                ref = paths(name)
            else:
                model = name
                source = v if group == "resident" else name
                ref = (MAIN if group == "resident" else group_root, v)
                cfg.update(key=v)
            info = inspect(folder / "weights" / model)
            if info["weight"] != cfg["key"] or (
                group == "combined"
                and (info["payload"], info["bytes"]) != (v["weights"], v["model_bytes"])
            ):
                raise ValueError(("Wrong weight", group, name))
            yield Profile(
                group,
                name,
                model,
                source,
                ref,
                info,
                cfg["inputs"],
                cfg["features"],
                cfg["input_bytes"],
                cfg["boundary_bytes"],
            )


def measured(profile, series):
    t = series["models"][profile.timing]
    if (series["warmup"], series["samples"]) != (6, 48) or t["resident_bytes"] <= 0:
        raise ValueError("Incomplete latency observations")
    if profile.group in ("narrow", "combined"):
        control = verify_single(profile.package)
        peak = "peak_allocated_above_idle"
    else:
        control = digest(OUT / profile.package / "SHA256SUMS")
        peak = "additional_peak_bytes"
    if series["package"] != control:
        raise ValueError("Another binary was timed")
    metrics = {"resident": t["resident_bytes"]}
    for b in ("1", "8"):
        if len(t[b]["samples_ms"]) != 48 or t[b]["median_ms"] <= 0 or t[b][peak] <= 0:
            raise ValueError(("Incomplete timing", profile.id))
        metrics["ms" + b] = t[b]["median_ms"]
        metrics["peak" + b] = t[b][peak]
    return metrics


if __name__ == "__main__":
    from collections import Counter

    items = list(plans(available=True))
    print(
        len(items),
        Counter(v.group for v in items),
        Counter(v.config["widths"] for v in items),
    )
