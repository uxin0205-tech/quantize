"""Isolate trainable pair selectors from the locked post-training pair study."""

from pathlib import Path

from region_layout import read

from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .twin_data import ROOT as PREVIOUS
from .twin_data import TwinBank, model
from .twin_data import labels as previous_labels
from .two_data import trained

ROOT = study(TAG) / "routing"
BATCHES = {"small": ("ae", "ag", "ab"), "large": ("le", "lg", "lb")}
FIXED = ("rs", "rh", "rt")
PARENT = "htx2"
START = model("yplain")
CONTROLS = {
    "w8": BASE,
    **{k: previous_labels()[k] for k in ("qs", "qh", "qh_x", "reshared")},
}


class RoutingBank(TwinBank):
    def __init__(self):
        super().__init__()
        for name in ("same2", "half2", PARENT, "yplain"):
            self.data(name)
        self.store = ROOT / "bank"
        self.store.mkdir(exist_ok=True, parents=True)
        if self.info("yplain")["recipe"]["paired"] != PARENT:
            raise ValueError("Changed starting assignments")

    def save(self, m, *args, **kwargs):
        if (ROOT / "finalists.json").exists() or m in self.cache:
            raise ValueError("Frozen routing experiment")
        # Check the same integer alphabet, repeated directional fields, and legal codes.
        from unittest.mock import patch

        from . import storage
        from .twin_data import validate

        with patch.object(storage, "validate", validate):
            return storage.Bank.save(self, m, *args, **kwargs)


def labels():
    return {
        "same_large": trained("rs"),
        "half_large": trained("rh"),
        "half_large_x": model("rlx2"),
        "t_large": model("rtx2"),
        **{
            p[1] + "_" + kind: model(p + "x2")
            for kind, group in BATCHES.items()
            for p in group
        },
    }


def source(k):
    if k == BASE:
        return study(TAG)
    return PREVIOUS if k in CONTROLS.values() else ROOT


def base():
    from .twin_study import nominate

    if nominate() != read(PREVIOUS / "finalists.json"):
        raise ValueError("Different upstream calibration")
    return {
        "parents": digest(PREVIOUS / "finalists.json"),
        "protocol": digest(Path(__file__).parent.parent / "docs/m04-routing-plan.md"),
        "scripts": {
            f: digest(Path(__file__).with_name(f + ".py"))
            for f in (
                "routing_data",
                "routing_baseline",
                "m04_qat",
                "twin_tune",
                "twin_quant",
            )
        },
    }
