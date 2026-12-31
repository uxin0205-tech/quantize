"""Replay each validation detection list using the original 384-image scoring routine."""

import os

from assess import REGISTRY
from config import ENGINE, PUB, WORK, read, score_path, sha
from evidence import publish
from final06 import b1
from pipeline import person_dir, se, target
from region_dev import person_subset
from study27 import baseball


def replay():
    from faster_coco_eval import COCO
    from verify_person import coco_bbox_ap

    train = se.LABELS.with_name("instances_train2017.json")
    val = se.LABELS.with_name("instances_val2017.json")
    subset = person_subset()
    dev_ids = {x["id"] for x in subset["images"]}
    ground = COCO(str(val))
    val_ids = sorted(ground.getImgIds())
    assert (
        len(dev_ids) == 384
        and len(val_ids) == 5000
        and not dev_ids.intersection(val_ids)
    )
    assert len(subset["annotations"]) == 827 and subset["source_sha256"] == sha(train)
    assert b1.PERSON / 32768 == 0.25
    original = read(se.BOXES)
    thresholds = []
    for mode, threshold in (("low", 0.001), ("mid", 0.10), ("main", 0.25)):
        code = "s16-" + mode
        source = se.CMP / "results" / (code + "-scores.json")
        record = read(source)
        assert (
            record["source_sha"]
            == sha(se.BOXES)
            == read(se.HERE / "sources.json")["boxes"]
        )
        assert record["annotations_sha"] == sha(val)
        assert record["matches_sha"] == sha(source.with_name(code + "-matches.npz"))
        stats = record["result"]
        predictions = [dict(p) for p in original if p["score"] >= threshold]
        assert stats["images"] == 5000 and stats["boxes"] == len(predictions)
        assert stats["box_threshold"] == threshold
        score = coco_bbox_ap(ground, predictions, val_ids, 1)
        assert abs(score["AP50_95"] * 100 - stats["AP"]) < 1e-7
        thresholds.append(
            dict(
                model="system_original",
                evaluation="no-flip",
                split="val2017",
                images=5000,
                person_threshold=threshold,
                boxes=len(predictions),
                person_AP=stats["AP"],
                person_AP50=stats["AP50"],
                person_AP75=stats["AP75"],
                boxes_SHA256=record["source_sha"],
                scores_SHA256=sha(source),
            )
        )
    publish(PUB / "person_thresholds.csv", thresholds)
    lookup = read(REGISTRY)["cases"]
    records = []
    for name, case in lookup.items():
        det_file = target(name, "detect")
        result = person_dir(name) / (se.BASE + "-scores.json")
        if not result.is_file():
            continue
        dev = read(score_path(name, "dev"))
        p = read(det_file)
        boxes = det_file.with_name("boxes.json")
        row = read(result)
        assert p["qms"] == dev["qms"] and dev["view"] == "dev"
        assert dev["data"]["source_sha256"] == subset["source_sha256"]
        assert row["source_sha"] == sha(boxes) == p["boxes_sha256"]
        assert row["annotations_sha"] == sha(val) and p["threshold"] == 0.25
        pred = read(boxes)
        assert len(pred) == p["boxes"] and all(
            r["score"] >= 0.25 and r["category_id"] == 1 for r in pred
        )
        saved = row["result"]
        score = coco_bbox_ap(ground, pred, val_ids, 1)
        diffs = [
            abs(100 * score[k] - saved[key])
            for k, key in (("AP50_95", "AP"), ("AP50", "AP50"), ("AP75", "AP75"))
        ]
        assert max(diffs) < 1e-7
        records.append(
            dict(
                run=name,
                backbone="C" + str(case["backbone"]),
                condition=case["condition"],
                seed=case["seed"] or "",
                evaluation="no-flip",
                QMS_SHA256=p["qms"],
                dev_train2017_images=len(dev_ids),
                val2017_images=len(val_ids),
                shared_image_ids=0,
                person_threshold=p["threshold"],
                dev_train2017_AP=dev["metrics"]["person_AP"],
                val2017_dev_scorer_AP=100 * score["AP50_95"],
                val2017_system_scorer_AP=saved["AP"],
                max_abs_AP_AP50_AP75_diff=max(diffs),
                boxes_SHA256=p["boxes_sha256"],
            )
        )
        print(
            name,
            "train sample",
            dev["metrics"]["person_AP"],
            "val with dev code",
            100 * score["AP50_95"],
            "val with system code",
            saved["AP"],
            "max difference",
            max(diffs),
        )
    assert records
    file = (
        PUB / "person_check.csv"
        if len(records) == len(lookup)
        else WORK / "preview/person_check.csv"
    )
    publish(file, records)


if __name__ == "__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert ENGINE.is_dir()
    with baseball.locations():
        replay()
