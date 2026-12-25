"""Constrain every coefficient-index change to one frozen alternative per group."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import storage
from .data import digest
from .levels_data import CONTROLS, recheck
from .levels_data import source as control_source
from .levels_features import entry_ids
from .routing_data import PARENT, RoutingBank
from .switch_candidates import ROOT, load, move
from .twin_codec import unpack_pair
from .twin_data import model, validate
from .twin_tune import is_twin
from .two_data import ZONES, trained

BATCHES = {"small": ("jr", "jw", "jx"), "large": ("kw", "kx")}
THRESHOLD = 0.035


def labels():
    return {
        p[1] + "_" + size: model(p + "x2")
        for size, batch in BATCHES.items()
        for p in batch
    }


def source(key):
    if key in CONTROLS.values():
        return control_source(key)
    if key not in labels().values():
        raise ValueError("Unknown hard-switch model")
    return ROOT


def scripts():
    return {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in (
            "switch_candidates",
            "switch_data",
            "switch_tune",
            "levels_data",
            "levels_tune",
            "routing_tune",
            "routing_quant",
            "twin_codec",
            "m04_qat",
            "m04_scan_fit",
            "m04_block",
        )
    }


def expanded(row):
    return unpack_pair(row) if is_twin(row) else row


class SwitchBank(RoutingBank):
    def __init__(self):
        super().__init__()
        self.store = ROOT / "bank"
        self.store.mkdir(exist_ok=True, parents=True)
        self.summary, self.moves = load(self)
        # Use the frozen intercept-only table path for integer graph bindings.
        self.features = {"c": {k: [0.0] * 16 for k in self.summary["rows"]}}

    def verify_item(self, k, before, after, method):
        n = math.prod(self.entries[k]["shape"])
        a = entry_ids(expanded(before), n)
        b = entry_ids(expanded(after), n)
        code = self.moves[method][k]
        pos, orig, nxt = move(a, code)
        chosen = b[np.arange(len(pos)), pos]
        if not np.all((chosen == orig) | (chosen == nxt)) or np.count_nonzero(
            a != b
        ) != np.count_nonzero(chosen != orig):
            raise ValueError(("Changed index outside allowed position", k))
        return {
            "zone": self.matrices[k],
            "size": n,
            "groups": len(a),
            "changed": int(np.count_nonzero(a != b)),
            "up": int(np.count_nonzero(chosen > orig)),
            "down": int(np.count_nonzero(chosen < orig)),
        }

    def check(self, m, items, regions):
        prefix = m[:2]
        if prefix not in BATCHES["small"] + BATCHES["large"]:
            raise ValueError("Unregistered switch policy")
        final = m == prefix + "x2"
        expected = (
            list(ZONES) if final else [ZONES[trained(prefix).split("_")[:3].index(m)]]
        )
        parent = self.data(PARENT if final else "yplain")
        ref = {k: r for k, r in parent.items() if self.owners[k] in expected}
        if list(regions) != expected or items.keys() != ref.keys():
            raise ValueError(("Incorrect switch membership", m))
        diagnostics = {}
        for k, row in items.items():
            old = ref[k]
            if k not in self.matrices:
                recheck(k, row, old)
                continue
            if not np.array_equal(old["alphabet"], row["alphabet"]):
                raise ValueError("The original table must be frozen")
            recheck(k, dict(row, stream=old["stream"]), old)
            validate(row, 2, self.entries[k]["shape"])
            diagnostics[k] = self.verify_item(k, old, row, prefix[1])
        return diagnostics

    def save(self, m, bits, values, recipe, stats, regions=None):
        if (ROOT / "finalists.json").exists() or bits != 2 or m in self.cache:
            raise ValueError("Incorrect or frozen switch model")
        diag = self.check(m, values, regions)
        with patch.object(storage, "validate", validate):
            return storage.Bank.save(
                self,
                m,
                bits,
                values,
                recipe,
                {**stats, "indices": diag},
                regions=regions,
            )

    def validate_run(self, p):
        keys = [*trained(p).split("_")[:3], p + "x2"]
        for name in keys:
            spec = self.info(name)
            self.check(name, self.data(name), spec["regions"])
        return {k: self.hashes[k] for k in keys}
