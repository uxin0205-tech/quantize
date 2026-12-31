"""Paired COCO AP changes for 5,000 images, following yolo_coco/code/paired.py."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import act_plan as p
import numpy as np
from final06.system_eval import LABELS
from sweep_det import OUT

DRAWS = 2000
SEED = 1229
CATEGORIES = {1: "person", 37: "ball", 39: "bat"}
ANN = LABELS.with_name("instances_val2017.json")
CACHE = p.WORK / "detector_draws" / p.sha(Path(__file__))[:12]


def path(y, cat):
    return CACHE / y / (CATEGORIES[cat] + ".json")


def inputs(y, cat):
    pred = OUT / y / ("boxes.json" if cat == 1 else CATEGORIES[cat] + ".json")
    info = p.read(OUT / y / "scores.json")
    meta = {
        "name": y,
        "cat": cat,
        "seed": SEED,
        "draws": DRAWS,
        "predictions": p.sha(pred),
        "annotations": p.sha(ANN),
        "score": p.sha(OUT / y / "scores.json"),
        "code": p.sha(Path(__file__)),
    }
    assert info["predictions"][pred.stem] == meta["predictions"]
    assert (
        info["images"] == 5000
        and meta["annotations"] == p.read(p.WORK / "sources.json")["instances"]
    )
    return pred, info["metrics"][CATEGORIES[cat] + "_AP"], meta


def sample(task):
    from faster_coco_eval import COCO, COCOeval_faster

    y, cat = task
    pred, point, meta = inputs(y, cat)
    f = path(y, cat)
    if f.exists():
        assert p.read(f)["design"] == meta
        return
    truth = COCO(str(ANN))
    ids = sorted(truth.getImgIds())
    ev = COCOeval_faster(
        truth,
        truth.loadRes(p.read(pred)),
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
    assert len(matches) == len(ids) == 5000
    ev._paramsEval.imgIds = list(range(1, len(ids) + 1))

    def evaluate(indices):
        ev._evalImgs_cpp = [matches[i] for i in indices]
        ev.accumulate()
        prec = np.asarray(ev.eval["precision"])
        assert prec.size == 1010 and prec.min() >= 0
        return float(100 * prec.mean())

    assert abs(point - evaluate(range(len(ids)))) < 1e-7
    rng = np.random.default_rng(SEED)
    values = [
        evaluate(np.sort(rng.integers(0, len(ids), len(ids))).tolist())
        for _ in range(DRAWS)
    ]
    p.write(f, {"design": meta, "point": point, "values": values})
    print(p.current(), y, CATEGORIES[cat], round(point, 4), DRAWS, flush=True)


def intervals():
    checked = {}
    rows = []
    for scope in p.SCOPES:
        for y in p.conditions(scope):
            for cat, label in CATEGORIES.items():
                rec = p.read(path(y, cat))
                _, value, config = inputs(y, cat)
                a = np.array(rec["values"])
                assert (
                    rec["design"] == config
                    and rec["point"] == value
                    and a.shape == (DRAWS,)
                )
                checked[y, cat] = (a, value)
                baseline = scope + "8"
                for k in dict.fromkeys([baseline, "input8"]):
                    base, point = checked[k, cat]
                    lo, hi = np.percentile(a - base, [2.5, 97.5])
                    rows.append(
                        {
                            "detector": y,
                            "metric": label + "_AP",
                            "reference": k,
                            "AP": value,
                            "reference_AP": point,
                            "delta": value - point,
                            "low_95": lo,
                            "high_95": hi,
                            "images": 5000,
                            "paired_draws": DRAWS,
                            "seed": SEED,
                        }
                    )
    return rows


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    p.jobs()
    jobs = [
        (k, cat)
        for cat in CATEGORIES
        for scope in p.SCOPES
        for k in p.conditions(scope)
    ]
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(sample, jobs))
    p.table(p.OUT / "tables/detector_intervals.csv", intervals())
