"""M04 region order: Backbone, SS2D, Transformer, Readout."""

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
DEST = CODE.parent
DATA = DEST.parent
REF = DATA / "mamba_backbone"
CACHE = DATA.parent / ".work/mamba_ss2d"
BASE = "w8"
BACKBONE = "n5"
PROFILE = "c6ptq"
WORK = CACHE / f"{PROFILE}_{BACKBONE}"
RAW = WORK / "raw"
METHODS = ("N", "P", "LSQ", "H", "W", "M")
BITS = (7, 6, 5, 4)
CASES = {f"{m.lower()}{b}": (m, b) for b in BITS for m in METHODS}
RUNS = (BASE, *CASES)
NEW = ("lsq7", "lsq6", "m7")
METRICS = ("AP", "AP50", "AP75")


def key(tag):
    return f"{BACKBONE}_{tag}_w8_w8"


def backbone_plan():
    if str(REF / "code") not in sys.path:
        sys.path.insert(0, str(REF / "code"))
    import plan

    assert plan.CODE == REF / "code" and plan.PROFILE == PROFILE
    return plan


def reference():
    """Use the same reviewed detector/crop validation and integer runner as the Backbone sweep."""
    plan = backbone_plan()
    from final06.protocol import read, sha

    proof = read(REF / "provenance.json")
    for script, digest in proof["code"].items():
        assert sha(REF / "code" / script) == digest
    assert proof["detector"]["profile"] == PROFILE
    assert set(proof["results"]) == set(plan.CASES)
    return plan, proof


def inputs(plan, proof):
    pixels, geo, info = plan.inputs()
    assert all(value == proof[k] for k, value in info.items())
    assert info["images"] == 5000 and info["crops"]["n"] == 11008
    assert info["threshold"] == 0.25 and proof["no_flip"]
    assert info["detector"]["profile"] == PROFILE
    return pixels, geo, info


def bank(plan, proof):
    from adaptive.storage import Bank

    class SS2DBank(Bank):
        def info(self, method):
            self.store = (CACHE if method in NEW else plan.ORIGIN) / "bank"
            return super().info(method)

        def save_region(self, method, values, recipe, logs):
            assert method in NEW
            self.store = CACHE / "bank"
            self.store.mkdir(exist_ok=True, parents=True)
            self.save(method, CASES[method][1], values, recipe, logs, ["ss2d"])

    source = SS2DBank("m04")
    assert source.counts["ss2d"] == 3210240
    assert sum(v == "ss2d" for v in source.owners.values()) == 21
    fixed = proof["results"][BACKBONE]["model"]
    assert fixed["key"] == key(BASE)
    assert fixed["bank_hashes"] == {
        m: source.info(m)["sha256"] for m in (BACKBONE, BASE)
    }
    return source
