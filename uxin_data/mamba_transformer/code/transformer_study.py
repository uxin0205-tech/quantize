"""M04 Transformer, with the selected Backbone N5 and SS2D N6."""

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
DEST = CODE.parent
DATA = DEST.parent
REF = DATA / "mamba_ss2d"
CACHE = DATA.parent / ".work/mamba_transformer"
PROFILE = "c6ptq"
BACKBONE, SS2D, BASE = "n5", "n6", "w8"
WORK = CACHE / f"{PROFILE}_{BACKBONE}_{SS2D}"
RAW = WORK / "raw"
PRIOR = CACHE.parent / "mamba_ss2d" / f"{PROFILE}_{BACKBONE}"
METHODS = ("N", "P", "LSQ", "H", "W", "Q")
BITS = (7, 6, 5, 4)
METRICS = ("AP", "AP50", "AP75")
CASES = {f"{m.lower()}{b}": (m, b) for b in BITS for m in METHODS}
RUNS = (BASE, *CASES)
NEW = ("lsq6", "lsq7")
REGION = "transformer"
sys.path.insert(0, str(REF / "code"))
import ss2d


def key(tag):
    return f"{BACKBONE}_{SS2D}_{tag}_w8"


def reference():
    plan, backbone = ss2d.reference()
    from final06.protocol import read, sha

    proof = read(REF / "provenance.json")
    assert proof["backbone_report_sha256"] == sha(ss2d.REF / "provenance.json")
    assert proof["backbone"] == BACKBONE and proof["no_flip"]
    assert proof["results"][SS2D]["model"]["key"] == key(BASE)
    for name, digest in proof["code"].items():
        assert sha(REF / "code" / name) == digest
    for name, digest in proof["engine"].items():
        assert sha(plan.ENGINE / name) == digest
    for field in ("detector", "annotations", "crops", "rom", "input_sha256"):
        assert proof[field] == backbone[field]
    return plan, proof


def bank(plan, proof):
    from adaptive.storage import Bank
    from final06.protocol import read

    class TransformerBank(Bank):
        def info(self, tag):
            self.store = (CACHE if tag in NEW else plan.ORIGIN) / "bank"
            return super().info(tag)

        def save_region(self, tag, values, recipe, logs):
            assert tag in NEW
            self.store = CACHE / "bank"
            self.store.mkdir(exist_ok=True, parents=True)
            self.save(tag, CASES[tag][1], values, recipe, logs, [REGION])

    source = TransformerBank("m04")
    assert source.counts[REGION] == 2293760
    assert list(source.matrices.values()).count(REGION) == 15
    assert list(source.owners.values()).count(REGION) == 26
    assert proof["results"][SS2D]["model"]["bank_hashes"] == {
        m: source.info(m)["sha256"] for m in (BACKBONE, SS2D, BASE)
    }
    # Only reuse calibration weights. Archived single-region AP used other inputs.
    for tag, (method, bits) in CASES.items():
        if tag in NEW:
            continue
        meta = source.info(tag)
        old = read(source.root / "dev" / f"w8_w8_{tag}_w8.json")
        assert old["bank_hashes"][tag] == meta["sha256"]
        assert meta["bits"] == bits and REGION in meta["regions"]
        if method == "Q":
            recipe = meta["recipe"]
            assert recipe["moments"] == "qkv" and recipe["nonuniform"]
            assert (
                recipe["cross_groups"]
                and recipe["reference"] == source.origin.meta["source_sha256"]
            )
    return source
