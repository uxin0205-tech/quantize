"""Frozen full deployment combinations for the M04 four-region model."""

import importlib
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

from infer import network
from region_layout import read

from .act_package import profiles
from .act_study import ROOT as ACT
from .act_study import cost
from .ans_fit import cases
from .data import digest, study
from .dev import BASE
from .m04_data import TAG
from .narrow_m04 import Narrow
from .narrow_probe import ROOT as FEATURE
from .narrow_probe import verified
from .narrow_study import ORIGINAL
from .narrow_study import cost as boundary_cost
from .packed_activations import install
from .resident_build import OUT
from .resident_measure import standalone
from .scale6_data import ROOT as SINGLE
from .scale6_data import decoding as single_decode
from .scale6_design import labels as single_labels
from .twin_data import ROOT as PAIRED
from .twin_data import decoding as pair_decode
from .twin_data import labels as pair_labels

MAIN = study(TAG)
ROOT = MAIN / "combined"
NAME = "m04-combined"
RUNTIME = OUT / NAME
FEATURES = "switch_switch_wide_wide"
A8 = "a8_a8_a8_a8"
A6 = "peak6_peak6_a8_a8"
A4 = "near6_peak4_peak6_a8"
WEIGHTS = {
    "w6467": (MAIN, "f6_f4_f6_c7"),
    "w5447": (MAIN, "f5_f4_f4_p7"),
    "w3338": (MAIN, "qa0vb_qa0vs_qa0vt_w8"),
    "w2338": (SINGLE, "nlx6_nlvs_nlvt_w8"),
    "w2228": (PAIRED, "htx2_htx2_htx2_w8"),
}
MODES = {
    "base": (A8, None),
    "input": (A6, None),
    "feature": (A8, FEATURES),
    "both": (A6, FEATURES),
    "lean": (A4, FEATURES),
}
NAMES = tuple(w + "_" + m for w in WEIGHTS for m in MODES)
REUSED = {
    BASE: (MAIN, BASE),
    **{w + "_base": spec for w, spec in WEIGHTS.items()},
    "w5447_input": (ACT, A6),
    "w5447_feature": (FEATURE, FEATURES),
}
NEW = tuple(k for k in NAMES if k not in REUSED)


def weight_files(spec):
    root, k = spec
    return root / "packed" / k


def validate_plan():
    main = cases(TAG)
    p = profiles()
    if (
        [spec[1] for spec in WEIGHTS.values()]
        != [
            main["balanced"],
            main["compact"],
            main["qa"],
            single_labels()["nl_x"],
            pair_labels()["qh_x"],
        ]
        or (p["a8"], p["balanced"], p["compact"]) != (A8, A6, A4)
        or read(FEATURE / "finalists.json")["chosen"]["9.5"] != FEATURES
        or (len(NAMES), len(NEW)) != (25, 18)
    ):
        raise ValueError("Changed combined design")


@lru_cache
def cost_summary():
    data = verified()["counts"]
    return {
        m: {
            "inputs": a,
            "features": f,
            "input_bytes": cost(a),
            "boundary_bytes": boundary_cost(data, f or ORIGINAL)["boundary_bytes"],
        }
        for m, (a, f) in MODES.items()
    }


def metadata(name, spec=None):
    w, m = name.split("_")
    root, k = WEIGHTS[w] if spec is None else spec
    d = read(root / "dev" / (k + ".json"))
    return {
        "weight": w,
        "key": k,
        "weights": d["payload_sha256"],
        "model_bytes": d["model_bytes"],
        **cost_summary()[m],
    }


def reference(name, spec=None):
    w, m = name.split("_")
    if spec is None:
        spec = WEIGHTS[w]
    source, key = spec
    policy = {SINGLE: single_decode, PAIRED: pair_decode}.get(source, nullcontext)
    with policy():
        tag, net = network(weight_files(spec))
    if tag != TAG or net.unused:
        raise ValueError(("Unknown model", key))
    a, f = MODES[m]
    install(net, a)
    return Narrow(net, f) if f else net


def deployed(name, folder=RUNTIME, *observers):
    with standalone(folder):
        return importlib.import_module("combined_infer").load_model(
            name, folder, *observers
        )


def paths(name):
    return REUSED.get(name, (ROOT, name))


def directory(name):
    root, k = paths(name)
    return root / "formal" / k / "coco"


def sources():
    return {
        "design": digest(Path(__file__)),
        "protocol": digest(Path(__file__).parent.parent / "docs/m04-combined-plan.md"),
        "profiles": digest(RUNTIME / "profiles.json"),
        "manifest": digest(RUNTIME / "SHA256SUMS"),
        "verification": digest(ROOT / "verified.json"),
        "nomination": {
            d.name: digest(d / "finalists.json") for d in (FEATURE, SINGLE, PAIRED)
        },
        "main": digest(MAIN / "locked.json"),
        "inputs": digest(ACT / "locked.json"),
    }
