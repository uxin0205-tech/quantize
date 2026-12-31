"""A documented learning-rate check after the inherited W4 recipe increased H5 holdout NMSE.

Keep the same H5 initialization, teacher, mask, objective, epochs, batches and seeds.
Never read the new development or formal AP when deciding the rate.
"""

import gc
import sys
from pathlib import Path
from unittest.mock import patch

import train
from config import (
    BACKBONES,
    FITS,
    INITIAL_RECEIPT,
    PROTOCOL,
    RATES,
    SEEDS,
    WORK,
    fit_path,
    key,
    locked,
    read,
    sha,
    tag,
    weights,
    write,
)
from run import run, worker

SCALES = (4, 10, 20)
PILOT = SEEDS[0]
REG = WORK / "rates"
CONTROL = REG / "protocol.json"
BEST = REG / "selection.json"
FINISH = REG / "complete.json"

# These receipts predate withdrawal of the second backbone. They are immutable.
INITIAL_CONTROL = "0b58e0eb79ac293f7017f99cc9222f2e730b50063d9c237af1a7a71be3227153"
INITIAL_SELECTION = "139db40683aec2dcb627a751d9d225832d0399e6f1bdc3efc835cc9e6dad1ea7"
INITIAL_FITS = "0382eac9dbb5ce13a4d55dc427b218a991ad2daee70e736de627f3ea43d49b6e"


def initial_study():
    if not CONTROL.exists() or sha(CONTROL) != INITIAL_CONTROL:
        return False
    assert sha(PROTOCOL) == INITIAL_RECEIPT
    assert sha(BEST) == INITIAL_SELECTION and sha(FINISH) == INITIAL_FITS
    assert read(CONTROL)["train"] == sha(Path(train.__file__))
    return True


def variant(b, s, d):
    assert b in BACKBONES and s in SEEDS and d in SCALES
    return f"c{b}d{d}s{s}"


def variant_key(b, s=None, *, teacher=False, d):
    if s is None:
        return key(b, teacher=teacher)
    assert not teacher
    return key(b).replace("_nh5_", f"_{variant(b, s, d)}_")


PILOTS = {variant(b, PILOT, d): (b, PILOT, d) for b in BACKBONES for d in SCALES}
ALL = {variant(b, s, d): (b, s, d) for b in BACKBONES for s in SEEDS for d in SCALES}


def setup():
    assert sha(PROTOCOL) == locked()
    before = read(fit_path(tag(6, PILOT)))
    assert before["metrics"]["holdout"][-1][1] > before["metrics"]["holdout"][0][1]
    if initial_study():
        return
    write(
        CONTROL,
        dict(
            original=sha(PROTOCOL),
            trigger=sha(fit_path(tag(6, PILOT))),
            change="Divide both inherited learning rates, all other settings unchanged",
            original_rates=list(RATES),
            divisors=list(SCALES),
            pilot=PILOT,
            confirmation=list(SEEDS[1:]),
            criterion="Smallest C6 epoch 4 / epoch 0 person-weighted check NMSE, then larger divisor",
            train=sha(Path(train.__file__)),
            adapter=sha(Path(__file__)),
        ),
    )
    print("Supplementary plan", sha(CONTROL), flush=True)


def plan(d):
    return patch.multiple(
        train,
        RATES=tuple(v / d for v in RATES),
        tag=lambda b, s: variant(b, s, d),
        key=lambda b, s=None, teacher=False: variant_key(b, s, teacher=teacher, d=d),
        WORK=REG,
    )


def choose():
    scores = {}
    sources = {}
    for d in SCALES:
        values = []
        for b in BACKBONES:
            name = variant(b, PILOT, d)
            sources[name] = sha(fit_path(name))
            rec = read(fit_path(name))
            with plan(d):
                assert rec["recipe"] == train.recipe(b, PILOT)
            curve = rec["metrics"]["holdout"]
            assert len(curve) == 5 and rec["metrics"]["steps"] == 404
            baseline = read(fit_path(tag(b, PILOT)))["metrics"]["holdout"][0]
            assert curve[0] == baseline
            values.append(curve[-1][1] / curve[0][1])
        assert len(values) == 1 and BACKBONES == (6,)
        scores[str(d)] = dict(C6=values[0], mean=values[0])
    d = min(SCALES, key=lambda k: (scores[str(k)]["mean"], -k))
    if initial_study():
        prior = read(BEST)
        assert all(prior["sources"][n] == h for n, h in sources.items())
        assert all(prior["scores"][k]["C6"] == v["C6"] for k, v in scores.items())
        assert d == prior["divisor"]
        return d
    write(
        BEST,
        dict(
            protocol=sha(CONTROL),
            sources=sources,
            scores=scores,
            divisor=d,
            rates=[v / d for v in RATES],
        ),
    )
    print("Locked scale", d, scores, flush=True)
    return d


def selected(d):
    return {variant(b, s, d): (b, s, d) for b in BACKBONES for s in SEEDS}


def stage(cases):
    import torch

    for b in BACKBONES:
        bank = weights(ALL)
        data = None
        for name, (i, s, d) in cases.items():
            if b != i:
                continue
            p = fit_path(name)
            if not p.is_file():
                if data is None:
                    data = train.read_features(b)
                with plan(d):
                    train.train_one(bank, b, s, *data)
            r = read(p)
            with plan(d):
                assert r["recipe"] == train.recipe(b, s)
            assert r["bank"] == bank.info(name)["sha256"] and r["checks"] == sha(
                p.with_suffix(".npz")
            )
            assert r["key"] == variant_key(b, s, d=d)
            gc.collect()
            torch.cuda.empty_cache()
        del bank, data


def process():
    from study27 import baseball, joint

    setup()
    assert all(fit_path(t).is_file() for t in FITS)
    with baseball.locations(), patch.multiple(joint, WMIN=train.LO, WMAX=train.HI):
        stage(PILOTS)
        d = choose()
        chosen = selected(d)
        stage(chosen)
        fits = {t: sha(fit_path(t)) for t in chosen}
        if initial_study():
            assert all(read(FINISH)["fits"][n] == h for n, h in fits.items())
        else:
            write(FINISH, dict(selection=sha(BEST), fits=fits))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["worker"]:
        worker(process)
    elif not sys.argv[1:]:
        setup()
        run(
            WORK / "rates-jobs",
            [*[fit_path(t) for t in PILOTS], BEST, FINISH],
            __file__,
        )
    else:
        raise SystemExit("Run without arguments")
