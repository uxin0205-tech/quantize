"""M04 Readout on YOLO C6 PTQ crops, with the previous three regions fixed."""

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
DEST = CODE.parent
DATA = DEST.parent
REF = DATA / "mamba_transformer"
CACHE = DATA.parent / ".work/mamba_readout"
PROFILE = "c6ptq"
BACKBONE, SS2D, TRANSFORMER, BASE = "n5", "n6", "h5", "w8"
WORK = CACHE / f"{PROFILE}_{BACKBONE}_{SS2D}_{TRANSFORMER}"
RAW = WORK / "raw"
METHODS = ("N", "P", "LSQ", "H", "W", "F")
BITS = (7, 6, 5, 4)
METRICS = ("AP", "AP50", "AP75")
CASES = {f"{m.lower()}{b}": (m, b) for b in BITS for m in METHODS}
RUNS = (BASE, *CASES)
NEW = ("lsq6", "lsq7")
REGION = "readout"
sys.path.insert(0, str(REF / "code"))
import transformer_study as transformer

ss2d = transformer.ss2d
PRIOR = transformer.WORK


def key(tag):
    return f"{BACKBONE}_{SS2D}_{TRANSFORMER}_{tag}"


def reference():
    plan, prev = transformer.reference()
    from final06.protocol import read, sha

    proof = read(REF / "provenance.json")
    assert proof["ss2d_report_sha256"] == sha(transformer.REF / "provenance.json")
    assert proof["backbone"] == BACKBONE and proof["ss2d"] == SS2D
    assert proof["no_flip"] and proof["detector"]["profile"] == PROFILE
    assert proof["results"][TRANSFORMER]["model"]["key"] == key(BASE)
    for name, digest in proof["code"].items():
        assert sha(REF / "code" / name) == digest
    for name, digest in proof["engine"].items():
        assert sha(plan.ENGINE / name) == digest
    for field in ("detector", "annotations", "crops", "rom", "input_sha256"):
        assert proof[field] == prev[field]
    assert proof["w8"] == prev["results"][SS2D]
    return plan, proof


def bank(plan, proof):
    from adaptive.storage import Bank
    from final06.protocol import read

    class ReadoutBank(Bank):
        def info(self, tag):
            self.store = (CACHE if tag in NEW else plan.ORIGIN) / "bank"
            return super().info(tag)

        def save_region(self, tag, values, recipe, logs):
            assert tag in NEW
            self.store = CACHE / "bank"
            self.store.mkdir(exist_ok=True, parents=True)
            self.save(tag, CASES[tag][1], values, recipe, logs, [REGION])

    source = ReadoutBank("m04")
    assert source.counts[REGION] == 83308
    assert list(source.matrices.values()).count(REGION) == 10
    assert list(source.owners.values()).count(REGION) == 20
    assert proof["results"][TRANSFORMER]["model"]["bank_hashes"] == {
        m: source.info(m)["sha256"] for m in (BACKBONE, SS2D, TRANSFORMER, BASE)
    }
    modes = {
        "N": ("flat", True, False),
        "P": ("plain", True, True),
        "H": ("flat", False, True),
        "F": ("focus", True, True),
    }
    for tag, (method, bits) in CASES.items():
        if tag in NEW:
            continue
        meta = source.info(tag)
        old = read(source.root / "dev" / f"w8_w8_w8_{tag}.json")
        assert old["bank_hashes"][tag] == meta["sha256"]
        assert meta["bits"] == bits and REGION in meta["regions"]
        if method in modes:
            recipe = meta["recipe"]
            assert (
                recipe["moments"],
                recipe["nonuniform"],
                recipe["cross_groups"],
            ) == modes[method]
            assert recipe["reference"] == source.origin.meta["source_sha256"]
    return source
