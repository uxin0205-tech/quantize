"""Audit archived S16 inputs against the source COCO train boxes. CPU only."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from adaptive import data
from final06.protocol import ROOT, original, read, sha, write
from final06.system_eval import LABELS

from .baseball import locations
from .control import OUT

CAL = OUT / "calibration"
ORIGINAL = LABELS.with_name("person_keypoints_train2017.json")
COCO = ROOT.parent / "yolo/coco2017"
SETS = ((128, 1220), (256, 1221), (128, 1222))


def checks():
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / "labels.txt"
        f.write_text("0 0.5 0.5 0.25 0.75\n4 0 1 1 1\n0 0 0 1 0 0.3 0.9 0 1\n")
        assert data.person_boxes(f) == [[0.375, 0.125, 0.625, 0.875], [0, 0, 1, 1]]
        for line in (
            "0 0 0 1 0 1",
            "0 0 0 0 1 0 0.2",
            "0 nan 0 1 1",
            "0 -0.1 0 1 1",
            "0 1 0 0.2 0",
        ):
            f.write_text(line)
            try:
                data.person_boxes(f)
            except ValueError:
                continue
            raise AssertionError(line)
        a = np.array([[0, 0, 1, 1], [0, 0, 0.5, 0.5]])
        np.testing.assert_allclose(iou(a, a[::-1]), [[0.25, 1], [1, 0.25]])


def iou(b, t):
    extent = np.maximum(
        0,
        np.minimum(b[:, None, 2:], t[None, :, 2:])
        - np.maximum(b[:, None, :2], t[None, :, :2]),
    )
    inter = extent.prod(-1)
    union = (
        (b[:, None, 2:] - b[:, None, :2]).prod(-1)
        + (t[None, :, 2:] - t[None, :, :2]).prod(-1)
        - inter
    )
    return inter / np.maximum(union, 1e-16)


def historical(path):
    # For reconstruction of the archived receipt only. The calibration never uses this list.
    old, counts = [], Counter()
    for line in (
        (COCO / "labels/train2017" / (path.stem + ".txt")).read_text().splitlines()
    ):
        fields = line.split()
        if not fields or int(fields[0]) != 0:
            continue
        x, y, w, h = map(float, fields[1:5])
        old.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        counts["polygon" if len(fields) > 5 else "box"] += 1
        counts["degenerate_old"] += min(w, h) <= 0
    return old, counts


def reference(ids):
    doc = read(ORIGINAL)
    sizes = {
        row["id"]: [row["width"], row["height"]] * 2
        for row in doc["images"]
        if row["id"] in ids
    }
    if set(sizes) != ids:
        raise ValueError("Missing COCO images")
    truth = defaultdict(list)
    for row in doc["annotations"]:
        idx = row["image_id"]
        if idx in ids and not row["iscrowd"] and row["category_id"] == 1:
            x, y, w, h = row["bbox"]
            truth[idx].append((np.array([x, y, x + w, y + h]) / sizes[idx]).tolist())
    return truth


def corrected(samples, truth):
    """Use one assignment (polygon envelope to COCO) for both old and new IoU."""
    from scipy.optimize import linear_sum_assignment

    aligned = []
    legacy = []
    counts = Counter()
    scores, before = [], []
    for path, label, boxes in samples:
        if label is not None or sha(path) != sha(
            ORIGINAL.parents[1] / "train2017" / path.name
        ):
            raise ValueError("Training pixels changed")
        arr = np.asarray(boxes)
        gt = np.asarray(truth[int(path.stem)])
        old, info = historical(path)
        if arr.shape != gt.shape or len(old) != len(gt):
            raise ValueError("Inconsistent number of people")
        mat = iou(arr, gt)
        i, j = linear_sum_assignment(-mat)
        if mat[i, j].min() < 0.999 or not np.array_equal(i, np.arange(len(gt))):
            raise ValueError("Check source annotations")
        counts.update(info)
        scores.extend(mat[i, j].tolist())
        before.extend(iou(np.array(old), gt)[i, j].tolist())
        aligned.append((path, None, gt[j].tolist()))
        legacy.append((path, None, old))
    row = {
        "images": len(samples),
        "annotations": len(scores),
        "polygon": counts["polygon"],
        "box": counts["box"],
        "degenerate_old": counts["degenerate_old"],
        "old_mean_iou": float(np.mean(before)),
        "old_ge50": sum(x >= 0.5 for x in before),
        "corrected_mean_iou": float(np.mean(scores)),
        "corrected_min_iou": min(scores),
        "corrected_ge50": sum(x >= 0.5 for x in scores),
    }
    return aligned, legacy, row


def official(samples, identity):
    lock = read(CAL / "labels.json")
    if sha(ORIGINAL) != lock["annotations_sha256"]:
        raise ValueError("COCO annotations changed")
    ref = reference({int(p.stem) for p, _, _ in samples["person"]})
    rows, _, stats = corrected(samples["person"], ref)
    recorded = next(r for r in lock["sets"] if r["seed"] == identity["seed"])
    if recorded["v2"] != identity["label_digest"] or any(
        recorded[k] != v for k, v in stats.items()
    ):
        raise ValueError("Different annotation match")
    return {**samples, "person": rows}


def audit():
    checks()
    with locations():
        all_data = {(n, seed): data.inputs_manifest(n, seed) for n, seed in SETS}
    ids = {int(p.stem) for items, _ in all_data.values() for p, _, _ in items["person"]}
    gt = reference(ids)
    rows = []
    for (n, seed), (items, receipt) in all_data.items():
        ref, legacy, row = corrected(items["person"], gt)
        old = data.audit_sources({**items, "person": legacy}, n, seed)
        archive = original("s16") / f"input_{n}_{seed}.json"
        if read(archive) != old:
            raise ValueError("Archived geometry or image identity not reproduced")
        absolute = data.audit_sources({**items, "person": ref}, n, seed)
        row.update(
            seed=seed,
            images_sha256=old["image_digest"],
            v1=old["label_digest"],
            v2=receipt["label_digest"],
            official=absolute["label_digest"],
            archived=sha(archive),
            labels_sha256=receipt["person_files"],
        )
        rows.append(row)
        print(
            seed, {k: v for k, v in row.items() if not isinstance(v, str)}, flush=True
        )
    write(
        CAL / "labels.json",
        {
            "annotation_file": ORIGINAL.name,
            "annotations_sha256": sha(ORIGINAL),
            "reader": sha(Path(data.__file__)),
            "sets": rows,
            "unique_images": len(ids),
            "unique_person_boxes": sum(map(len, gt.values())),
            "crowds": False,
            "match": "One-to-one maximum total IoU, polygon envelope matched to normalized non-crowd COCO person box. Both readers use this ordering. Every image SHA-256 matches.",
        },
    )


if __name__ == "__main__":
    audit()
