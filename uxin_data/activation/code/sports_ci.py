"""Replay BBAT and MLB scores and resample groups to keep related copies together."""

import os
from pathlib import Path
from unittest.mock import patch

import act_plan as p
import numpy as np
from baseball_eval import target
from study27 import baseball

DRAWS = 2000
SEED = 1229
SPLITS = (("bbat", "formal-val", 683, 258), ("mlb", "test", 408, 408))


def dest(y, corpus, c):
    return p.WORK / "sports_draws" / y / f"{corpus}_{c}.json"


def paired(ground, pred, ids, cat, groups, point):
    from faster_coco_eval import COCOeval_faster

    ev = COCOeval_faster(
        ground,
        ground.loadRes(pred),
        "bbox",
        separate_eval=True,
        print_function=lambda *args: None,
    )
    ev.params.imgIds = ids
    ev.params.catIds = [cat]
    ev.params.areaRng = ev.params.areaRng[:1]
    ev.params.areaRngLbl = ["all"]
    ev.params.maxDets = [100]
    ev.evaluate()
    matches = list(ev._evalImgs_cpp)
    n = len(ids)
    assert len(matches) == n == len(groups)

    def value(order):
        ev._paramsEval.imgIds = list(range(1, len(order) + 1))
        ev._evalImgs_cpp = [matches[i] for i in order]
        ev.accumulate()
        prec = np.asarray(ev.eval["precision"])
        assert prec.size == 1010 and prec.min() >= 0
        return float(prec.mean())

    assert abs(value(range(n)) - point) < 1e-9
    rng = np.random.default_rng(SEED)
    k = int(groups.max()) + 1
    values = []
    for _ in range(DRAWS):
        group_weights = np.bincount(rng.integers(0, k, k), minlength=k)
        order = np.repeat(np.arange(n), group_weights[groups]).tolist()
        values.append(100 * value(order))
    return values


def replay(y, corpus, count, metas, groups):
    import metrics
    import torch
    from score_integer import rows_to_units

    data = p.read(target(y))
    file = target(y).with_name(corpus + ".bin")
    scores = data[corpus]
    assert p.sha(file) == data[corpus + "_outputs"] and scores["images"] == count
    assert data["design"]["dataset"] == p.sha(baseball.DIR / "sources.json")
    raw = torch.from_numpy(np.fromfile(file, dtype=np.int16).reshape(count, 300, 12))
    rows = metrics.rows_for(
        lambda a: a, [([rows_to_units(raw)], [None] * count, metas)]
    )
    for c in ("ball", "bat") if corpus == "bbat" else ("ball",):
        out = dest(y, corpus, c)
        stamp = {
            "design": p.sha(target(y)),
            "code": p.sha(Path(__file__)),
            "groups": len(set(groups)),
            "seed": SEED,
            "draws": DRAWS,
            "object": c,
            "corpus": corpus,
        }
        if out.exists():
            assert p.read(out)["source"] == stamp
            continue
        with patch.object(metrics, "coco_bbox_ap", lambda *parts: parts):
            args = metrics.ap(rows, c)
        point = scores[c + "_ap"]["AP50_95"]
        values = paired(*args, groups, point)
        p.write(out, {"source": stamp, "point": 100 * point, "values": values})
        print(p.current(), y, corpus, c, round(100 * point, 4), flush=True)


def intervals():
    rows = []
    checked = {}
    for corpus, _, n, g in SPLITS:
        for scope in p.SCOPES:
            for y in p.conditions(scope):
                for c in ("ball", "bat") if corpus == "bbat" else ("ball",):
                    r = p.read(dest(y, corpus, c))
                    assert r["source"] == {
                        "design": p.sha(target(y)),
                        "code": p.sha(Path(__file__)),
                        "groups": g,
                        "seed": SEED,
                        "draws": DRAWS,
                        "object": c,
                        "corpus": corpus,
                    }
                    a = np.array(r["values"])
                    assert a.shape == (DRAWS,) and np.isfinite(a).all()
                    assert (
                        r["point"]
                        == 100 * p.read(target(y))[corpus][c + "_ap"]["AP50_95"]
                    )
                    checked[y, c] = (a, r["point"])
                    for k in dict.fromkeys([scope + "8", "input8"]):
                        base, value = checked[k, c]
                        lo, hi = np.percentile(a - base, [2.5, 97.5])
                        rows.append(
                            {
                                "detector": y,
                                "metric": corpus + "_" + c + "_AP",
                                "reference": k,
                                "AP": r["point"],
                                "reference_AP": value,
                                "delta": r["point"] - value,
                                "low_95": lo,
                                "high_95": hi,
                                "images": n,
                                "groups": g,
                                "paired_draws": DRAWS,
                                "seed": SEED,
                            }
                        )
    return rows


def main():
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    with baseball.locations(), torch.inference_mode():
        import metrics
        from common import group

        assert baseball.identity() == p.read(baseball.DIR / "sources.json")
        for corpus, split, count, groups in SPLITS:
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
            for scope in p.SCOPES:
                for y in p.conditions(scope):
                    replay(y, corpus, count, metas, indices)
    p.table(p.OUT / "tables/sports_intervals.csv", intervals())


if __name__ == "__main__":
    main()
