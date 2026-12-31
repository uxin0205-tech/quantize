"""CPU-only paired AP replay from the serialized QAT and PTQ predictions."""

import csv
import os
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
from assess import REGISTRY
from config import DEST, WORK, read, sha
from pipeline import person_dir, se, target

FOLDER = WORK / "paired"
SPORT_SEED = 1229
SPORT_DRAWS = 2000
COCO_RAW = WORK.parent / "yolo_coco"
COCO_TABLE = DEST / "audit" / "coco_detections.csv"


def dest(name, domain):
    return FOLDER / (name + "-" + domain + ".npz")


def save(name, domain, source, ids, groups, seed, **data):
    from final06.system_pose import save as save_npz

    path = dest(name, domain)
    row = dict(
        source=sha(source), ids=np.asarray(ids), groups=groups, seed=seed, **data
    )
    if not path.is_file():
        save_npz(path, row)
    with np.load(path, allow_pickle=False) as cache:
        assert set(cache.files) == set(row)
        for k, x in row.items():
            np.testing.assert_array_equal(cache[k], x)
    print(
        name,
        domain,
        groups,
        "units",
        {key: round(val[0], 4) for key, val in data.items()},
        flush=True,
    )


def coco(plan):
    from study27 import resampling as rs

    weighted = se.scoring()[1].weighted_ap
    with patch.object(rs, "ROOT", FOLDER):
        # Use the user's unmodified, single-view system on the same images.
        original = read(se.HERE / "reference.json")
        assert original["source"] == sha(se.HERE / "sources.json")
        assert original["raw"] == sha(se.RAW)
        folder = se.HERE / "scores/reference"
        a, report, digest = rs.verified(folder, original["raw"], se.LABELS, weighted)
        assert report == original["scores"] and report["code"] == "s16-m04"
        assert report["images"] == 5000 and report["box_threshold"] == 0.25
        samples = rs.sampled("pose-reference", a, digest, weighted)
        save(
            "reference",
            "pose",
            folder / (se.BASE + "-scores.json"),
            a["image_ids"],
            5000,
            rs.SEED,
            pose_AP=samples,
        )
        folder = se.CMP / "results"
        with patch.object(rs, "BASE", "s16-main"):
            a, report, digest = rs.verified(
                folder,
                sha(se.BOXES),
                se.LABELS.with_name("instances_val2017.json"),
                weighted,
            )
        assert (
            report["images"] == 5000
            and report["box_threshold"] == 0.25
            and report["boxes"] == original["scores"]["boxes"]
        )
        samples = rs.sampled("person-reference", a, digest, weighted)
        save(
            "reference",
            "person",
            folder / "s16-main-scores.json",
            a["image_ids"],
            5000,
            rs.SEED,
            person_AP=samples,
        )
        for name in plan:
            for domain in ("person", "pose"):
                people = domain == "person"
                folder = person_dir(name) if people else target(name, "pose").parent
                src = target(name, "detect" if people else "pose")
                scores = folder / (se.BASE + "-scores.json")
                if not (src.exists() and scores.exists()):
                    continue
                cache = dest(name, domain)
                if cache.exists():
                    with np.load(cache, allow_pickle=False) as z:
                        assert z["source"] == sha(scores) and z["seed"] == rs.SEED
                        assert len(z[domain + "_AP"]) == rs.DRAWS + 1
                    continue
                p = read(src)
                digest = p["boxes_sha256" if people else "outputs"]
                ann = (
                    se.LABELS.with_name("instances_val2017.json")
                    if people
                    else se.LABELS
                )
                a, result, h = rs.verified(folder, digest, ann, weighted)
                assert result["images"] == 5000 and result["box_threshold"] == 0.25
                if not people:
                    assert result == p["scores"]
                draws = rs.sampled(domain + "-" + name, a, h, weighted)
                assert draws.shape == (10001,) and np.isfinite(draws).all()
                save(
                    name,
                    domain,
                    scores,
                    a["image_ids"],
                    5000,
                    rs.SEED,
                    **{domain + "_AP": draws},
                )


def coco_detections(plan):
    """Check the separate COCO detection study against these exact C6 models."""
    with COCO_TABLE.open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    assert len(records) == len(plan) == 7 and {r["run"] for r in records} == set(plan)
    for r in records:
        name = r["run"]
        assert plan[name]["backbone"] == 6 and r["key"] == plan[name]["key"]
        assert r["dataset"] == "COCO val2017" and r["images"] == "5000"
        assert r["flip"] == "False" and r["method"] == plan[name]["condition"]
        assert float(r["person_floor"]) == 0.25 and float(r["ball_bat_floor"]) == 0.001
        det = read(target(name, "detect"))
        assert r["file_sha256"] == det["qms"] and int(r["qms_bytes"]) == det["bytes"]
        person = read(person_dir(name) / (se.BASE + "-scores.json"))["result"]
        assert int(r["person_boxes"]) == person["boxes"]
        for metric in ("AP", "AP50", "AP75"):
            assert abs(float(r["person_" + metric]) - person[metric]) < 1e-7
    return {r["run"]: r for r in records}


def coco_sports(plan):
    """Evaluate COCO sports ball and baseball bat using the same image draws as Person."""
    from study27 import resampling as rs
    from xtcocotools.coco import COCO
    from xtcocotools.cocoeval import COCOeval

    records = coco_detections(plan)
    ann = se.LABELS.with_name("instances_val2017.json")
    meta = read(COCO_RAW / "plan.json")
    assert meta["annotations"] == sha(ann) and not meta["flip"]
    assert meta["thresholds"] == [0.25, 0.001, 0.001]
    ground = COCO(str(ann))
    ids = sorted(ground.getImgIds())
    assert len(ids) == 5000
    score = se.scoring()[1]
    with patch.object(rs, "ROOT", FOLDER):
        for name, row in records.items():
            key = row["key"]
            source = COCO_RAW / "scores" / (key + ".json")
            rec = read(source)
            assert rec["plan_sha256"] == sha(COCO_RAW / "plan.json")
            assert rec["inputs_sha256"] == sha(COCO_RAW / "inputs.json")
            assert rec["images"] == 5000 and not rec["flip"]
            assert meta["models"][key]["qms_sha256"] == row["file_sha256"]
            assert (
                rec["predictions_sha256"]
                == row["predictions_sha256"]
                == sha(COCO_RAW / "predictions" / (key + ".npz"))
            )
            values = {}
            for cat, field in ((37, "ball"), (39, "bat")):
                f = source.with_suffix(f".{cat}.json")
                pred = read(f)
                assert len(pred) == int(row[field + "_boxes"])
                assert all(
                    p["category_id"] == cat and p["score"] >= 0.001 for p in pred
                )
                with redirect_stdout(StringIO()):
                    ev = COCOeval(ground, ground.loadRes(pred), "bbox")
                    ev.params.catIds = [cat]
                    ev.params.imgIds = ids
                    ev.evaluate()
                    ev.accumulate()
                    ev.summarize()
                for ix, suffix in enumerate(("_AP", "_AP50", "_AP75")):
                    k = field + suffix
                    assert abs(ev.stats[ix] * 100 - float(row[k])) < 1e-7
                    assert float(row[k]) == rec["metrics"][k]
                packed = score.pack_eval(ev)
                np.testing.assert_array_equal(packed["image_ids"], ids)
                samples = rs.sampled(
                    name + "-coco-" + field, packed, sha(f), score.weighted_ap
                )
                assert abs(samples[0] - float(row[field + "_AP"])) < 1e-7
                values["coco_" + field + "_AP"] = samples
            save(name, "coco_sports", source, ids, 5000, rs.SEED, **values)


def person_subsets():
    """Show the spread across 384-image subsets, holding detections fixed."""

    from config import PUB, score_path
    from evidence import publish
    from study27 import resampling as rs
    from xtcocotools.coco import COCO
    from xtcocotools.cocoeval import COCOeval

    weighted = se.scoring()[1].weighted_ap
    ann = se.LABELS.with_name("instances_val2017.json")
    ground = COCO(str(ann))
    ids = np.array(sorted(ground.getImgIds()))
    n, size, draws, seed = len(ids), 384, 10000, 1219
    assert n == 5000
    rows = []
    for name, config in read(REGISTRY)["cases"].items():
        if config["condition"] != "PTQ":
            continue
        assert name == "c6ptq"
        boxes = target(name, "detect").with_name("boxes.json")
        dev = read(score_path(name, "dev"))
        assert dev["qms"] == read(target(name, "detect"))["qms"]
        assert dev["data"]["person"] == size and dev["view"] == "dev"
        a, full, digest = rs.verified(person_dir(name), sha(boxes), ann, weighted)
        np.testing.assert_array_equal(a["image_ids"], ids)
        assert full["box_threshold"] == 0.25
        rng = np.random.default_rng(seed)
        values = np.empty(draws)
        # Repeat images are allowed between subsets only. Recompute AP
        # with a single confidence ranking across the sampled images.
        mask = np.zeros(n, dtype=bool)
        for i in range(draws):
            mask.fill(False)
            mask[rng.choice(n, size, replace=False)] = True
            take = np.flatnonzero(mask[a["groups"]])
            sample = {
                "gt": a["gt"],
                "groups": a["groups"][take],
                "tp": a["tp"][:, take],
                "fp": a["fp"][:, take],
            }
            values[i] = weighted(sample, mask.astype(float))
            if i == 0:
                # Cross-check a full COCO evaluation independent of the masks.
                with redirect_stdout(StringIO()):
                    ev = COCOeval(ground, ground.loadRes(read(boxes)), "bbox")
                    ev.params.catIds = [1]
                    ev.params.imgIds = ids[mask].tolist()
                    ev.evaluate()
                    ev.accumulate()
                    ev.summarize()
                assert len(ev.params.imgIds) == size
                np.testing.assert_allclose(
                    values[i], 100 * ev.stats[0], rtol=0, atol=1e-7
                )
        assert np.isfinite(values).all()
        p025, p50, p975 = np.quantile(values, [0.025, 0.5, 0.975])
        rows.append(
            dict(
                run=name,
                evaluation="no-flip",
                split="val2017",
                images=n,
                subset_size=size,
                draws=draws,
                sampling="without replacement within each draw",
                seed=seed,
                person_threshold=0.25,
                full_AP=full["AP"],
                p025=p025,
                median=p50,
                p975=p975,
                count_AP_ge_60=int((values >= 60).sum()),
                dev_train2017_AP=dev["metrics"]["person_AP"],
                matches_SHA256=digest,
            )
        )
    assert len(rows) == 1
    publish(PUB / "person_subsets.csv", rows)


def partition():
    from metrics import batches, images_for
    from samples import group

    metadata = [
        [(g, r) for _, g, r in batch] for batch in batches(images_for("formal-val"), 8)
    ]
    ids = [r["image"] for group_data in metadata for _, r in group_data]
    units = defaultdict(list)
    for i, f in enumerate(ids):
        units[group(f)].append(i)
    assert len(set(ids)) == len(ids) == 683 and len(units) == 258
    blocks = list(units.values())
    rng = np.random.default_rng(SPORT_SEED)
    samples = [list(range(683))]
    samples.extend(
        [
            [i for g in rng.integers(0, 258, 258) for i in blocks[g]]
            for _ in range(SPORT_DRAWS)
        ]
    )
    return metadata, ids, samples


def bbat(plan):
    import torch
    from paired_s16 import Matches
    from score_integer import rows_to_units
    from sports import fields, output, result
    from study27 import baseball

    torch.set_num_threads(1)
    with baseball.locations():
        from metrics import ap, rows_for

        assert baseball.identity() == read(baseball.DIR / "sources.json")
        metadata, ids, samples = partition()

        def unpack(pred):
            off = 0
            for group in metadata:
                n = len(group)
                yield (
                    [rows_to_units(torch.from_numpy(pred[off : off + n]))],
                    [None] * n,
                    group,
                )
                off += n
            assert off == len(pred)

        for name in plan:
            if not result(name).exists():
                continue
            rec = read(result(name))
            assert rec["bbat_outputs"] == sha(output(name, "bbat"))
            if dest(name, "bbat").exists():
                with np.load(dest(name, "bbat"), allow_pickle=False) as prior:
                    assert prior["source"] == sha(result(name))
                    np.testing.assert_array_equal(prior["ids"], ids)
                continue
            prediction = np.fromfile(output(name, "bbat"), dtype="<i2").reshape(
                683, 300, 12
            )
            rows = rows_for(lambda y: y, unpack(prediction))
            assert [r["image"] for r in rows] == ids
            values = {}
            for cat in ("ball", "bat"):
                scorer = Matches(rows, cat)
                draws = np.array([scorer(ix) for ix in samples])
                reference = fields(name, rec)[cat + "_AP"]
                first = ap([rows[i] for i in samples[1]], cat)["AP50_95"] * 100
                np.testing.assert_allclose(
                    draws[:2], [reference, first], rtol=0, atol=1e-7
                )
                assert np.isfinite(draws).all()
                values[cat + "_AP"] = draws
            save(name, "bbat", result(name), ids, 258, SPORT_SEED, **values)


if __name__ == "__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    jobs = read(REGISTRY)["cases"]
    if sys.argv[1:] == ["coco"]:
        coco(jobs)
    elif sys.argv[1:] == ["coco_sports"]:
        coco_sports(jobs)
    elif sys.argv[1:] == ["subsets"]:
        person_subsets()
    elif sys.argv[1:] == ["bbat"]:
        bbat(jobs)
    else:
        raise SystemExit(
            "Choose coco, coco_sports, subsets or bbat with CUDA_VISIBLE_DEVICES empty"
        )
