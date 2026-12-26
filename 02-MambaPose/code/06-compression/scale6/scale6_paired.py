"""Paired AP contrasts for the fixed 5 MB selector and multiplier experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from .act_paired import contrast
from .m04_data import receipt
from .m04_paired import DRAWS, SEED, N, bootstrap
from .scale6_data import PARENTS, ROOT, origin
from .scale6_design import labels
from .scale6_study import verify
from .two_study import result


def pairs():
    goals = {
        "qa_x": [
            "qd",
            "original_qat",
            "qg",
            "qa",
            "qa_s",
            "qa_c",
            "qa_u",
            "qa0v",
            "w8",
        ],
        "qa_s": ["qa", "qa_c"],
        "qa_c": ["qa", "qa_u"],
        "qa_u": ["qa"],
        "qa": ["qd", "adapt16", "qg", "original_qat"],
        "qg": ["adapt32", "original_qat"],
        "qd": ["dense16"],
        "adapt16": ["dense16", "adapt32", "original"],
        "adapt32": ["original"],
        "ql": ["qa"],
        "qr": ["ql"],
        "ql_x": ["ql", "qa_x", "qa0v", "original_qat", "w8"],
        "qr_x": ["qr", "ql_x", "qa_x", "qa0v", "original_qat", "w8"],
    }
    goals.update(
        {
            "scale": ["adapt16", "original"],
            "proposal": ["scale", "adapt16", "original"],
            "feedback": ["proposal", "scale", "adapt16", "original"],
            "nf": ["feedback", "qa", "original_qat"],
            "nl": ["feedback", "nf", "ql", "original_qat"],
            "nf_x": ["nf", "qa_x", "original_qat", "qa0v", "qd", "w8"],
            "nl_x": ["nl", "nf_x", "ql_x", "qr_x", "original_qat", "qa0v", "w8"],
        }
    )
    models = {**labels(), **PARENTS}
    if set(goals) | {b for v in goals.values() for b in v} != set(models):
        raise ValueError("Missing contrasts")
    return {
        a + "_minus_" + b: (models[a], models[b])
        for a, refs in goals.items()
        for b in refs
    }


def get(k):
    root = origin(k)
    r = bootstrap(k, root)
    if root == ROOT and abs(r["point"] - result(k, root=ROOT)["scores"]["AP"]) > 1e-8:
        raise ValueError("Unmatched result")
    return r


def compare(series, lock):
    if (
        set(series) != set(lock["records"])
        or len({r["membership"] for r in series.values()}) != 1
        or any(
            r["payload_sha256"] != lock["records"][k]["payload_sha256"]
            for k, r in series.items()
        )
    ):
        raise ValueError("Different policies or paired populations")
    delta = {
        name: {"candidate": a, "control": b, **contrast(series, [a], [b])}
        for name, (a, b) in pairs().items()
    }
    return {
        "images": N,
        "draws": DRAWS,
        "seed": SEED,
        "membership": series[PARENTS["w8"]]["membership"],
        "points": {k: r["point"] for k, r in series.items()},
        "matches": {k: r["matches_sha256"] for k, r in series.items()},
        "differences": delta,
    }


def main(ready):
    lock = verify()
    keys = list(lock["records"])
    (ROOT / "paired_draws").mkdir(exist_ok=True)
    if ready:
        keys = [
            k
            for k in keys
            if (origin(k) / "formal" / k / "coco/scores.json").exists()
            and (
                origin(k) == ROOT
                or (origin(k) / "paired_draws" / (k + ".json")).exists()
            )
        ]
    with ProcessPoolExecutor(max_workers=4) as tasks:
        data = dict(zip(keys, tasks.map(get, keys), strict=True))
    if len(keys) == len(lock["records"]):
        receipt(ROOT / "paired.json", compare(data, lock))
        print("Verified", len(pairs()), "paired AP contrasts")
    else:
        print("Cached", len(keys), "of", len(lock["records"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready", action="store_true")
    main(p.parse_args().ready)
