"""Paired wrist and elbow accuracy on COCO and on frames containing sports objects."""

import argparse
import functools
import operator

import design as d
import numpy as np
from collect_results import avg, ci, precision
from final06.system_eval import LABELS

INSTANCE_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def slices(ids):
    path = LABELS.with_name("instances_val2017.json")
    assert d.sha(path) == INSTANCE_SHA
    doc = d.read(path)
    names = {r["id"]: r["name"] for r in doc["categories"]}
    np.testing.assert_array_equal(sorted(x["id"] for x in doc["images"]), ids)
    result = {}
    for cat, tag, n in ((39, "baseball bat", 97), (37, "sports ball", 169)):
        assert names[cat] == tag
        keys = {x["image_id"] for x in doc["annotations"] if x["category_id"] == cat}
        assert len(keys) == n
        result[tag] = np.isin(ids, sorted(keys))
    return result


def image_metrics(row, sets, ids):
    root = d.WORK / row["detector"] / "scores" / row["pose"]
    img = np.loadtxt(
        root / "s16-m04-images.csv", delimiter=",", dtype=np.int64, skiprows=1
    )
    assert img.shape == (5000, 7)
    np.testing.assert_array_equal(img[:, 0], ids)
    assert img[:, 5].sum() == 16671 and np.all(img[:, 6] <= img[:, 5])
    assert abs(100 * img[:, 6].sum() / 16671 - float(row["arms"])) < 1e-7
    with np.load(root / "s16-m04-matches.npz") as f:
        np.testing.assert_array_equal(img[:, 1], f["gt"])
        np.testing.assert_array_equal(ids, f["image_ids"])
        groups, tp, fp = f["groups"], f["tp"], f["fp"]
    ident = {
        k: row[k] for k in ("yolo", "group", "scope", "method", "detector", "pose")
    }
    details = {}
    for tag, mask in sets.items():
        gt, _, _, _, count, hits = map(int, img[mask, 1:].sum(0))
        take = mask[groups]
        ap = precision(tp[:, take], fp[:, take], gt)[5]
        details[tag] = {
            "subset": tag,
            **ident,
            "images": int(mask.sum()),
            "GT": gt,
            "arms_labelled": count,
            "AP": float(ap.mean()),
            "AP50": ap[0],
            "AP75": ap[5],
            "arms_hit": hits,
            "arms": 100 * hits / count,
        }
    return details, img[:, 5:], d.sha(root / "s16-m04-images.csv")


def arm_summary(out, rows, means, labelled, hits):
    # All models see the same annotations. Average hits across seeds within
    # each image before drawing paired samples to retain that dependence.
    members = [
        [
            i
            for i, r in enumerate(rows)
            if (r["yolo"], r["group"]) == (m["yolo"], m["group"])
        ]
        for m in means
    ]
    assert [len(idx) for idx in members] == [int(m["n"]) for m in means]
    assert sorted(i for idx in members for i in idx) == list(range(len(rows)))
    ref = {m["yolo"]: j for j, m in enumerate(means) if m["group"] == "ptq"}
    assert ref["PTQ"] == 0 and members[0] == [0]
    x = np.stack([hits[idx].mean(axis=0) for idx in members], axis=1)
    n = len(labelled)
    assert n == 5000 and labelled.sum() == 16671 and x.shape == (n, len(means))
    np.testing.assert_allclose(
        x.sum(0), [float(m["arms_hit"]) for m in means], rtol=0, atol=1e-7
    )
    scores = 100 * x.sum(0) / labelled.sum()
    np.testing.assert_allclose(
        scores, [float(m["arms"]) for m in means], rtol=0, atol=1e-7
    )
    rng = np.random.default_rng(1213)
    samples = []
    for _ in range(50):
        w = np.stack(
            [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(200)]
        ).astype(float)
        denom = w @ labelled
        assert min(denom) > 0
        samples.append(100 * (w @ x) / denom[:, None])
    draws = np.concatenate(samples)
    counts = hits.sum(axis=1)
    records = []
    for j, m in enumerate(means):
        k = ref[m["yolo"]]
        diff = draws[:, j] - draws[:, 0]
        records.append(
            {
                **{
                    key: m[key]
                    for key in (
                        "yolo",
                        "group",
                        "scope",
                        "method",
                        "n",
                        "AP",
                        "wrists",
                        "elbows",
                        "arms",
                        "arms_hit",
                    )
                },
                "delta_arms": float(scores[j] - scores[0]),
                **ci("arms", diff),
                **ci("arms_family", diff, 0.05 / max(1, len(means) - 1)),
                "pose_arms": float(scores[j] - scores[k]),
                **ci("pose_arms", draws[:, j] - draws[:, k]),
                "arm_wins": int((counts[members[j]] > counts[0]).sum()),
            }
        )
    d.table(out / "arms.csv", records)


def summarize(out):
    rows = d.rows(out / "results.csv")
    means = d.rows(out / "summary.csv")
    ids = np.array(sorted(x["id"] for x in d.read(LABELS)["images"]), dtype=int)
    sets = slices(ids)
    all_hits = []
    details = {k: [] for k in sets}
    manifest = []
    for row in rows:
        records, values, checksum = image_metrics(row, sets, ids)
        if not all_hits:
            labelled = values[:, 0].copy()
        np.testing.assert_array_equal(values[:, 0], labelled)
        all_hits.append(values[:, 1].copy())
        for key, record in records.items():
            details[key].append(record)
        manifest.append(
            {"detector": row["detector"], "pose": row["pose"], "image_sha256": checksum}
        )
    hits = np.stack(all_hits)
    arm_summary(out, rows, means, labelled, hits)
    summary = []
    for key, mask in sets.items():
        ref = details[key][0]
        assert ref["pose"] == "ptq" and ref["detector"] == "c6ptq"
        # Resample images, keeping the number of annotated arm joints per image.
        rng = np.random.default_rng(1213)
        n = int(mask.sum())
        w = np.stack(
            [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(10000)]
        ).astype(float)
        denom = w @ labelled[mask]
        assert min(denom) > 0
        output = w @ hits[:, mask].astype(float).T
        delta = (output - output[:, :1]) * (100 / denom[:, None])
        for gr in means:
            idx = [
                i
                for i, r in enumerate(rows)
                if (r["group"], r["yolo"]) == (gr["group"], gr["yolo"])
            ]
            assert len(idx) == int(gr["n"])
            members = [details[key][i] for i in idx]
            summary.append(
                {
                    "subset": key,
                    **{k: gr[k] for k in ("yolo", "scope", "method", "group", "n")},
                    **{k: ref[k] for k in ("images", "GT", "arms_labelled")},
                    **{
                        k: avg(members, k)
                        for k in ("AP", "AP50", "AP75", "arms_hit", "arms")
                    },
                    **{
                        "delta_" + k: avg(members, k) - ref[k]
                        for k in ("AP", "arms", "arms_hit")
                    },
                    **ci("arms", delta[:, idx].mean(1)),
                }
            )
    d.table(out / "sports.csv", summary)
    d.table(
        out / "audit/sports_pairs.csv",
        functools.reduce(operator.iadd, details.values(), []),
    )
    d.table(out / "audit/image_receipts.csv", manifest)
    print(
        len(rows),
        "pairs",
        [(k, int(m.sum()), int(labelled[m].sum())) for k, m in sets.items()],
        int(np.logical_and(*sets.values()).sum()),
        "overlapping images",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    assert __debug__
    summarize(d.WORK / "preview" if parser.parse_args().preview else d.DEST)
