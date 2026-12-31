"""Resample the new detector results using the same seeds and units as the reference."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import act_plan as p
import detection_ci as dc
import numpy as np
import sports_ci as sc
from fx_det import NAMES
from study27 import baseball


def sports():
    import torch

    with baseball.locations(), torch.inference_mode():
        import metrics
        from common import group

        assert baseball.identity() == p.read(baseball.DIR / "sources.json")
        for corpus, split, count, groups in sc.SPLITS:
            metas = [
                (a, r)
                for batch in metrics.batches(metrics.images_for(split), 8)
                for _, a, r in batch
            ]
            assert len(metas) == count
            keys, indices = np.unique(
                [group(r["image"]) for _, r in metas], return_inverse=True
            )
            assert len(keys) == groups
            for name in NAMES:
                sc.replay(name, corpus, count, metas, indices)


def corpus_draws(y, corpus, cat):
    if corpus == "coco":
        rec = p.read(dc.path(y, cat))
        _, point, meta = dc.inputs(y, cat)
        assert rec["design"] == meta and rec["point"] == point
        n = 5000
        groups = n
    else:
        rec = p.read(sc.dest(y, corpus, cat))
        _, _, n, groups = next(r for r in sc.SPLITS if r[0] == corpus)
        assert rec["source"] == {
            "design": p.sha(sc.target(y)),
            "code": p.sha(p.CODE / "sports_ci.py"),
            "groups": groups,
            "seed": sc.SEED,
            "draws": sc.DRAWS,
            "object": cat,
            "corpus": corpus,
        }
    arr = np.asarray(rec["values"])
    assert arr.shape == (dc.DRAWS,) == (sc.DRAWS,) and dc.SEED == sc.SEED
    return rec["point"], arr, n, groups


def results():
    for b in p.BITS:
        y, ref = f"fxdet{b}", f"uniform{b}"
        for corpus, cat, label in [("coco", k, v) for k, v in dc.CATEGORIES.items()] + [
            ("bbat", "ball", "ball"),
            ("bbat", "bat", "bat"),
            ("mlb", "ball", "ball"),
        ]:
            score, a, n, g = corpus_draws(y, corpus, cat)
            base, d, n0, g0 = corpus_draws(ref, corpus, cat)
            assert (n, g) == (n0, g0)
            lo, hi = np.percentile(a - d, [2.5, 97.5])
            yield {
                "bits": b,
                "dataset": corpus,
                "category": label,
                "images": n,
                "groups": g,
                "baseline_AP": base,
                "post_silu_int32_AP": score,
                "delta": score - base,
                "low_95": lo,
                "high_95": hi,
                "paired_draws": len(a),
                "seed": dc.SEED,
            }


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("coco", "sports"))
    if cli.parse_args().task == "coco":
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(pool.map(dc.sample, [(n, c) for c in dc.CATEGORIES for n in NAMES]))
    else:
        sports()
