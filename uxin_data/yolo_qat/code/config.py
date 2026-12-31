"""C6 / H5 / C7 / H6 study with the original training provenance."""

import csv
import statistics
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

CODE = Path(__file__).resolve().parent
DEST = CODE.parent
DATA = DEST.parent
ROOT = DATA.parent
WORK = ROOT / ".work/yolo_qat"
ENGINE = ROOT / ".work/quantize"
DEPLOY = ENGINE / "deploy/06-int16"
ROM = DEPLOY / "rom"
BBAT = DATA / "yolo_bbathead"
Z = BBAT / "z1fp"
PRIOR = ROOT / ".work/z1fp"
STUDY = ENGINE / "runs/final06/study27"
sys.path[:0] = [
    str(CODE),
    str(BBAT / "code"),
    str(Z / "code"),
    str(DATA / "int16/code"),
    str(ENGINE),
]

from final06.protocol import COMMIT, ZONES, read, sha, write
from head_plan import ORIGIN as ORIGIN
from head_plan import bank_path, check_anchors

BACKBONES = (6,)
SEEDS = (1221, 1222, 1223)
VIEWS = ("dev",)
# The user narrowed the scope after fitting. Never rewrite the fit provenance.
INITIAL_RECEIPT = "de22682bd2596db02cf5c594ca0f7634a97c585a0307a9c6e42b1fe4682391dc"
WIDTH = 5
ARM = "person"
EPOCHS = 4
SPLITS = {"train": 192, "check": 64}
RATES = (0.003, 0.00075)
PROTOCOL = WORK / "design.json"
OUT = WORK / "bank"
PUB = DEST / "audit"


def tag(bits, seed=None):
    assert bits in BACKBONES and seed in (*SEEDS, None)
    return f"c{bits}" + ("ptq" if seed is None else f"q{seed}")


def key(bits, seed=None, *, teacher=False):
    assert not (seed and teacher)
    neck = "w8" if teacher else ("nh5" if seed is None else tag(bits, seed))
    return f"vp{bits}_{neck}_vp7_vh6"


CASES = {tag(b, s): (b, s) for b in BACKBONES for s in (None, *SEEDS)}
FITS = {t: (b, s) for t, (b, s) in CASES.items() if s}


def cache(bits):
    return WORK / f"cache-c{bits}"


def fit_path(run):
    return WORK / "fits" / f"{run}.json"


def score_path(run, view):
    if view != "dev":
        raise ValueError("This QAT evaluation accepts original images only")
    return WORK / "measurements" / f"{run}-{view}.json"


def model_path(run):
    return WORK / "models" / run


def weights(additional=()):
    from fit_head import HeadBank

    class AdaptedBank(HeadBank):
        def __init__(self):
            super().__init__()
            self.store = OUT
            self.store.mkdir(exist_ok=True, parents=True)

        @contextmanager
        def lookup(self, name):
            if name in FITS or name in additional:
                yield
            else:
                with super().lookup(name):
                    yield

    return AdaptedBank()


def model(bank, config):
    from direct16 import bind
    from infer import network

    with TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp) / "raw"
        rec = bank.export(config, folder)
        bank.verify_file(config, folder)
        name, net = network(folder)
        assert name == "s16"
        return bind(net, ROM), rec["payload_sha256"]


def selection():
    table = ROOT / "03-Combined/data/QAT.csv"
    scores = defaultdict(dict)
    with table.open(encoding="utf-8-sig") as src:
        for r in csv.DictReader(src):
            if r["model"] != "YOLO":
                continue
            assert r["images"] == "5000" and r["mamba_bits"] == "6/4/6/7"
            seed = int(r["seed"])
            assert seed not in scores[r["arm"]]
            scores[r["arm"]][seed] = float(r["Pose_AP"])
    assert len(scores) == 8 and all(sorted(v) == list(SEEDS) for v in scores.values())
    means = {a: statistics.mean(v.values()) for a, v in scores.items()}
    assert max(means, key=means.get) == ARM
    return dict(
        scores={k: {str(s): x for s, x in d.items()} for k, d in scores.items()},
        means=means,
        sha256=sha(table),
    )


def design():
    check_anchors()
    origin = read(Z / "audit/evidence.json")
    anchor = origin["records"]["vh6"]
    systems = read(ENGINE / "runs/final06/system/sources.json")
    old = read(STUDY / "neck/fits/n27p1221.json")["recipe"]
    assert origin["system"] == COMMIT == systems["base"]["commit"]
    assert (
        old["arm"] == ARM
        and old["epochs"] == EPOCHS
        and (old["lr_weight"], old["lr_scale"]) == RATES
    )
    assert old["script"] == sha(ENGINE / "study27/joint.py") and old["loader"] == sha(
        ENGINE / "study27/neck.py"
    )
    assert anchor["key"] == key(6) and anchor["qms_sha256"] == sha(
        PRIOR / "models/vh6.qms"
    )
    banks = {n: sha(bank_path(n) / "ints.npz") for n in ("vp6", "nh5", "vp7", "vh6")}
    assert all(banks[n] == v for n, v in anchor["bank_hashes"].items())
    v = read(DATA / "int16/verification.json")
    hashes = {n: sha(ROM / (n + "-int16.bin")) for n in ("s16", "m04")}
    assert (
        all(hashes[n] == v[n]["rom"] for n in hashes) and hashes["s16"] == origin["rom"]
    )
    assert all(v[n]["storage"] == "signed INT16" for n in hashes)
    assert v["m04"]["qms"] == sha(DEPLOY / "06-m04/models/w6467.qms")
    assert (ROOT / "03-Combined/deployment/current").resolve() == DEPLOY
    return dict(
        system=COMMIT,
        source=systems["base"]["inputs"]["s16"],
        bank=banks,
        ptq_anchor=anchor["qms_sha256"],
        activation="dynamic grouped A8",
        lut="signed INT16",
        rom=hashes,
        mamba=v["m04"]["qms"],
        method=ARM,
        selection=selection(),
        previous_recipe=old,
        regions=list(ZONES["s16"]),
        config={t: key(*spec) for t, spec in CASES.items()},
        teachers={str(b): key(b, teacher=True) for b in BACKBONES},
        train_only="neck matrices, uniform H5 codes and steps",
        signed=[-16, 15],
        step_bounds=[0.8, 1.25],
        masks=[0.5, 0.5],
        epochs=EPOCHS,
        final_checkpoint="epoch 4 only",
        seeds=list(SEEDS),
        learning_rates=list(RATES),
        training_images=SPLITS,
        batch_size=2,
        steps_per_epoch=101,
        split_digest=sha(STUDY / "neck/cache/index.json"),
        grading=dict(
            views=list(VIEWS),
            development=[384, 600, 256],
            formal=[5000, 683, 408],
            person_threshold=0.25,
            pose="fixed w6467, batch 1 Joint4",
            no_early_selection=True,
        ),
        code={
            f: sha(ENGINE / f)
            for f in (
                "study27/neck.py",
                "study27/joint.py",
                "study27/plan.py",
                "final06/s16_study.py",
                "adaptive/grids.py",
                "adaptive/storage.py",
            )
        },
    )


def locked():
    registered = read(PROTOCOL)
    if sha(PROTOCOL) == INITIAL_RECEIPT:
        # Project only this exact pre-existing receipt to the active scope.
        registered["grading"]["views"] = ["dev"]
        registered["bank"].pop("vp5")
        registered["teachers"].pop("5")
        registered["config"] = {
            n: cfg for n, cfg in registered["config"].items() if n.startswith("c6")
        }
    assert VIEWS == ("dev",) and registered == design()
    return sha(PROTOCOL)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d = design()
    if not PROTOCOL.exists():
        write(PROTOCOL, d)
    print("YOLO QAT previous means", d["selection"]["means"])
    print(
        "Checkpoint, C6, H5, C7, H6, INT16 and old training code verified",
        locked(),
    )
