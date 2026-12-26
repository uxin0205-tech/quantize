"""Prespecified COCO comparisons for 2-bit weights and their multiplier tuning."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .act_paired import contrast
from .data import study
from .dev import BASE
from .m04_data import TAG, receipt
from .m04_paired import DRAWS, SEED, N, bootstrap
from .two_data import ROOT, labels, tuning
from .two_study import result, verify

EXTRA = {"w8": BASE, "t3": "t3_t3_t3_w8", "qa": "qa0vb_qa0vs_qa0vt_w8"}


def pairs():
    data = []
    for control in ("raw2", "dense2", "zero2", "tri2", "flip2", "tails2", "t3", "w8"):
        data.append(("adapt2", control))
    for control in ("qat_dense2", "qat_raw2", "qa", "w8"):
        data.append(("qat_adapt2", control))
    data.extend(
        [
            ("flip2", "zero2"),
            ("tails2", "dense2"),
            ("dense2", "zero2"),
            ("raw2", "dense2"),
            ("zero2", "tri2"),
        ]
    )
    for code in ("3228", "2338"):
        tag = "adapt2_" + code
        data.extend(
            [
                (tag, "dense2_" + code),
                (tag, "adapt2"),
                (tag, "t3"),
                ("qat_" + tag, "qat_adapt2"),
                ("qat_" + tag, "qa"),
                ("qat_" + tag, "w8"),
            ]
        )
    data.extend(
        [("adapt2_3228", "adapt2_2338"), ("qat_adapt2_3228", "qat_adapt2_2338")]
    )
    for code in tuning().values():
        data.append(("qat_" + code, code))
    names = {**labels(), **EXTRA}
    if {k for pair in data for k in pair} != set(names) or len(data) != len(set(data)):
        raise ValueError("Wrong contrast membership")
    return {a + "_minus_" + b: (names[a], names[b]) for a, b in data}


def origin(k):
    return study(TAG) if k in EXTRA.values() else ROOT


def get(k):
    source = origin(k)
    v = bootstrap(k, source)
    if source == ROOT and abs(v["point"] - result(k)["scores"]["AP"]) > 1e-8:
        raise ValueError("AP differs")
    return v


def compare(series):
    if (
        set(series) != set(labels().values()) | set(EXTRA.values())
        or len({r["membership"] for r in series.values()}) != 1
    ):
        raise ValueError("Unequal image lists")
    differences = {
        k: {"candidate": a, "control": b, **contrast(series, [a], [b])}
        for k, (a, b) in pairs().items()
    }
    extra = {}
    names = labels()
    for prefix in ("raw2", "dense2"):
        a, b = [names[k] for k in ("qat_adapt2", prefix)]
        c, d = [names[k] for k in ("adapt2", "qat_" + prefix)]
        extra["training_by_" + prefix] = {
            "plus": [a, b],
            "minus": [c, d],
            **contrast(series, [a, b], [c, d]),
        }
    return {
        "images": N,
        "seed": SEED,
        "draws": DRAWS,
        "membership": series[BASE]["membership"],
        "matches": {k: r["matches_sha256"] for k, r in series.items()},
        "points": {k: r["point"] for k, r in series.items()},
        "differences": differences,
        "interactions": extra,
    }


def main(ready):
    keys = verify()["formal_keys"] + list(EXTRA.values())
    (ROOT / "paired_draws").mkdir(exist_ok=True)
    todo = keys
    if ready:
        todo = [
            k
            for k in keys
            if (origin(k) / "formal" / k / "coco/scores.json").is_file()
            and (
                origin(k) == ROOT
                or (origin(k) / "paired_draws" / (k + ".json")).is_file()
            )
        ]
    with ProcessPoolExecutor(max_workers=4) as p:
        data = dict(zip(todo, p.map(get, todo), strict=True))
    if len(todo) == len(keys):
        receipt(ROOT / "paired.json", compare(data))
        print("Finished", len(pairs()), "paired differences and 2 interactions")
    else:
        print("Cached", len(todo), "of", len(keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
