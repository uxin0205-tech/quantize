"""Score raw predictions with all 5,000 original images, including every negative."""

import sys
import time
from pathlib import Path

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster, __version__
from study import (
    ANNOTATIONS,
    AP,
    BASE,
    FLOORS,
    FULL,
    IDS,
    IMAGES,
    PLAN,
    RUN,
    SYSTEM,
    WORK,
    read,
    sha,
    write,
)

PRED = WORK / "predictions"
SCORES = WORK / "scores"
SCORES.mkdir(exist_ok=True)
sys.path.insert(0, str(SYSTEM / "experiments/actshape-bat"))
from common import candidates, filter_bats


def prepare():
    dataset = read(IMAGES)
    assert sha(ANNOTATIONS) == dataset["annotations"] == read(PLAN)["annotations"]
    samples = {
        s["image_id"]: s for g in dataset["groups"].values() for s in g["samples"]
    }
    ground = COCO(str(ANNOTATIONS))
    assert len(samples) == 5000 and set(samples) == set(ground.getImgIds())
    return ground, samples


def predictions(key, raw, samples):
    output = {i: [] for i in IDS}
    for task in ("detect", "pose"):
        data = raw[task]
        assert data.shape[1] == 7 and np.isfinite(data).all()
        labels = data[:, 0].astype(int)
        assert set(labels) <= samples.keys()
        values = data[:, 1:].astype(np.float32)
        if key != "fp32":
            values[:, :4] /= 16
            values[:, 4] /= 32768
        assert (values[:, 4] >= FLOORS[int(task == "pose")]).all()
        bins = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
        grouped = {
            int(labels[start]): values[start:end]
            for start, end in zip(bins, bins[1:])
            if end > start
        }
        assert len(grouped) == len(set(labels)) and sum(
            map(len, grouped.values())
        ) == len(data)
        for image_id, rows in sorted(grouped.items()):
            s = samples[image_id]
            for n in (0,) if task == "detect" else (1, 2):
                found = candidates(
                    rows, int(n == 2), s["geom"], s["hw"], False, floor=FLOORS[n]
                )
                if n:
                    found = filter_bats(found, [], "nms", FLOORS[n])
                for box in found:
                    x, y, r, b = box["bbox"]
                    output[IDS[n]].append(
                        dict(
                            image_id=image_id,
                            category_id=IDS[n],
                            score=box["confidence"],
                            bbox=[x, y, r - x, b - y],
                        )
                    )
    return output


def metrics(ground, predictions, ids, categories=IDS):
    items = [p.copy() for c in categories for p in predictions[c]]
    assert items
    det = ground.loadRes(items)
    evaluator = COCOeval_faster(ground, det, "bbox", print_function=lambda *args: None)
    evaluator.params.imgIds = ids
    evaluator.params.catIds = list(categories)
    evaluator.evaluate()
    evaluator.accumulate()
    assert list(evaluator.params.imgIds) == ids and list(
        evaluator.params.catIds
    ) == list(categories)
    assert evaluator.params.maxDets[-1] == 100
    assert np.allclose(evaluator.params.iouThrs, np.arange(50, 96, 5) / 100)
    prec = evaluator.eval["precision"][:, :, :, 0, -1]
    assert prec.shape == (10, 101, len(categories)) and np.min(prec) >= 0
    result = {}
    for i, c in enumerate(categories):
        name = AP[IDS.index(c)]
        for tag, slice_ in [("AP", slice(None)), ("AP50", 0), ("AP75", 5)]:
            result[name + "_" + tag] = float(100 * np.mean(prec[slice_, :, i]))
        result[name + "_boxes"] = len(predictions[c])
    return result


def compare(key, person, ground, ids, plan):
    # Compare with the independent per-frame run when available. Never import its AP.
    sources = {r["key"]: r["run"] for r in plan["series"]["qat"]}
    if key == "fp32":
        folder = SYSTEM / "comparision/work"
        path = folder / "s16.json"
        assert sha(path) == read(RUN / "system/sources.json")["boxes"]
        reference = [p for p in read(path) if p["score"] >= FLOORS[0]]
    elif key == FULL or key in sources:
        folder = (
            RUN / "system/detections/w8"
            if key == FULL
            else BASE / "yolo_qat/system/detections" / sources[key]
        )
        if not (folder / "proof.json").exists():
            return None
        proof = read(folder / "proof.json")
        assert (
            proof["images"] == 5000
            and proof["qms"] == plan["models"][key]["qms_sha256"]
        )
        path = folder / "boxes.json"
        assert sha(path) == proof["boxes_sha256"]
        reference = read(path)
    else:
        return None
    reference_metrics = metrics(ground, {1: reference}, ids, (1,))
    if key != "fp32":
        assert reference == person, (key, len(person), len(reference))
    return dict(
        boxes_sha256=sha(path), identical=reference == person, **reference_metrics
    )


def score(key, ground, samples, plan):
    path = SCORES / (key + ".json")
    if not (PRED / (key + ".json")).exists():
        return
    file = PRED / (key + ".npz")
    rec = read(PRED / (key + ".json"))
    assert rec["key"] == key and rec["inputs_sha256"] == sha(IMAGES) and not rec["flip"]
    assert rec["plan_sha256"] == sha(PLAN) and rec["predictions_sha256"] == sha(file)
    ids = sorted(samples)
    if path.exists():
        assert read(path)["predictions_sha256"] == rec["predictions_sha256"]
        return
    with np.load(file, allow_pickle=False) as raw:
        assert sorted(raw["ids"].tolist()) == ids
        rows = predictions(key, raw, samples)
    scores = metrics(ground, rows, ids)
    check = compare(key, rows[1], ground, ids, plan)
    for c in IDS[1:]:
        dest = SCORES / (key + f".{c}.json")
        write(dest, rows[c])
    write(
        path,
        dict(
            **rec,
            metrics=scores,
            person_check=check,
            scorer=__version__,
            scorer_sha256=sha(Path(__file__)),
        ),
    )
    print(
        key,
        *[round(scores[m + "_AP"], 5) for m in AP],
        "B1 check",
        check and check["identical"],
        flush=True,
    )


def main():
    gt, samples = prepare()
    plan = read(PLAN)
    pending = ["fp32", *plan["models"]]
    while pending:
        for key in list(pending):
            if (PRED / (key + ".json")).is_file():
                score(key, gt, samples, plan)
                pending.remove(key)
        if "--watch" not in sys.argv or not pending:
            break
        if read(WORK / "status.json")["state"] == "error":
            raise RuntimeError("Inference failed. See validation.log")
        time.sleep(15)


if __name__ == "__main__":
    main()
