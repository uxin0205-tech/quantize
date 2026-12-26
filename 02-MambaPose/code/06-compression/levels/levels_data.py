"""One conditional rule per region, with realized INT8 levels in the existing slots."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from region_layout import write

from .data import digest, study
from .dev import BASE
from .levels_features import ROOT, verified
from .m04_data import TAG
from .routing_data import PARENT, RoutingBank
from .routing_data import ROOT as ROUTING
from .routing_data import labels as fixed
from .storage import flatten
from .twin_codec import HEAD
from .twin_data import ROOT as TWIN
from .twin_data import model, validate
from .twin_tune import is_twin
from .two_data import ZONES, trained

BATCHES = {"small": ("vc", "vw", "vx", "vp"), "large": ("mw", "mx")}
CONTROLS = {
    "w8": BASE,
    "qh_x": model(PARENT),
    "e_small": fixed()["e_small"],
    "e_large": fixed()["e_large"],
}


def labels():
    return {
        p[1] + "_" + size: model(p + "x2")
        for size, profiles in BATCHES.items()
        for p in profiles
    }


def source(key):
    if key == BASE:
        return study(TAG)
    if key == CONTROLS["qh_x"]:
        return TWIN
    if key in CONTROLS.values():
        return ROUTING
    if key not in labels().values():
        raise ValueError(("Unrecognized conditional model", key))
    return ROOT


def scripts():
    return {
        k: digest(Path(__file__).with_name(k + ".py"))
        for k in (
            "levels_data",
            "levels_tune",
            "levels_features",
            "routing_tune",
            "m04_qat",
            "routing_quant",
            "twin_codec",
            "m04_scan_fit",
            "m04_block",
        )
    }


def formula(rule, feature, zone, base):
    slot = ZONES.index(zone)
    offset = np.array(rule["intercept"][slot], dtype=np.float32)
    slope = np.array(rule["slope"][slot], dtype=np.float32)
    t = np.array(feature, dtype=np.float32)
    if any(
        v.shape != (16,) or not np.isfinite(v).all() for v in (offset, slope, t)
    ) or np.any(abs(t) > 1):
        raise ValueError("Invalid regional model")
    step = (offset + slope * t).clip(-0.125, 0.125)
    return np.rint(base * (1 + step)).clip(-127, 127).astype(np.int8)


def recheck(name, values, parent):
    """Only the alphabet, the selected pair and unpaired gains may change."""
    if parent.keys() != values.keys():
        raise ValueError(("Changed field inventory", name))
    for f, v in values.items():
        old = parent[f]
        if (
            v.shape != old.shape
            or v.dtype != old.dtype
            or v.dtype not in (np.int8, np.int16)
        ):
            raise TypeError(("Changed size or type", name, f))
        if f == "mult" and "alphabet" in parent:
            if is_twin(parent) and (
                not np.array_equal(v[:HEAD], old[:HEAD])
                or not np.array_equal(v[HEAD:] & -64, old[HEAD:] & -64)
            ):
                raise ValueError(("Changed scales or left selector", name))
        elif f == "alphabet":
            if not np.array_equal(np.sign(v), np.sign(old)) or np.any(
                np.diff(v.reshape(4, 4).astype(int), axis=1) <= 0
            ):
                raise ValueError(("Grid topology changed", name))
        elif not np.array_equal(v, old):
            raise ValueError(("Unexpected weight change", name, f))


class LevelsBank(RoutingBank):
    """A matrix may store a different realization but has no trainable local table.

    The ordinary bank requires identical tables throughout a region. Here each
    realized table must instead match the very same regional intercept and slope
    applied to the previously frozen feature of that matrix.
    """

    def __init__(self):
        super().__init__()
        self.store = ROOT / "bank"
        self.store.mkdir(parents=True, exist_ok=True)
        self.features = verified(self)["features"]
        self.rules = None

    def check(self, m, items, regions, rule):
        p = m[:2]
        if p not in BATCHES["small"] + BATCHES["large"] or rule["policy"] != p[1]:
            raise ValueError("Unregistered conditional model")
        final = m == p + "x2"
        expected = list(ZONES) if final else [ZONES[trained(p).split("_")[:3].index(m)]]
        if list(regions) != expected:
            raise ValueError(("Inconsistent zones", regions))
        parent = self.data(PARENT if final else "yplain")
        base = {k: r for k, r in parent.items() if self.owners[k] in regions}
        if base.keys() != items.keys():
            raise ValueError("Wrong matrix membership")
        for k, row in items.items():
            orig = base[k]
            recheck(k, row, orig)
            if k not in self.matrices:
                continue
            z = self.matrices[k]
            target = formula(rule, self.features[p[1]][k], z, orig["alphabet"])
            validate(row, 2, self.entries[k]["shape"])
            if not np.array_equal(target, row["alphabet"]):
                raise ValueError(("Not a shared regional rule", m, k))
        if rule["policy"] == "c" and np.any(rule["slope"]):
            raise ValueError("Nonconstant intercept baseline")

    def save(self, m, bits, values, recipe, stats, regions=None):
        if (
            bits != 2
            or m in self.cache
            or (ROOT / "finalists.json").exists()
            or self.rules is None
        ):
            raise ValueError("Incorrect or frozen experiment")
        self.check(m, values, regions, self.rules)
        target = self.store / m
        if target.exists():
            raise FileExistsError(target)
        raw = flatten(values)
        with TemporaryDirectory(dir=self.store) as tmp:
            dest = Path(tmp) / "entry"
            dest.mkdir()
            np.savez(dest / "ints.npz", **raw)
            spec = {
                "id": m,
                "tag": TAG,
                "regions": regions,
                "bits": bits,
                "recipe": recipe,
                "base_sha256": self.hashes["w8"],
                "sha256": digest(dest / "ints.npz"),
                "regional_rule": self.rules,
            }
            write(dest / "spec.json", spec)
            write(dest / "diagnostics.json", stats)
            dest.rename(target)
        return spec

    def validate_run(self, p):
        keys = [*trained(p).split("_")[:3], p + "x2"]
        rule = self.info(keys[-1])["regional_rule"]
        for k in keys:
            spec = self.info(k)
            if spec["regional_rule"] != rule:
                raise ValueError("Inconsistent conditional training")
            self.check(k, self.data(k), spec["regions"], rule)
        return {k: self.hashes[k] for k in keys}
