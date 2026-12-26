"""Independent box diagnostics. Does a smaller projected edge error survive held-out detection?"""

from collections import defaultdict

import numpy as np

from final06.protocol import read
from final06.system_catalog import write_csv
from final06.system_eval import LABELS, boxes_for

from .yolo import ROOT


def edges(bbox):
    x, y, w, h = bbox
    return np.array([x, y, x + w, y + h])


def match(det, gt):
    used = {}
    for box in sorted(boxes_for(det), key=lambda x: -x["score"]):
        p = edges(box["bbox"])
        best, ident = 0.5, None
        for key, (q, _, _) in gt[box["image_id"]].items():
            if key in used:
                continue
            wh = np.maximum(0, np.minimum(p[2:], q[2:]) - np.maximum(p[:2], q[:2]))
            intersection = wh.prod()
            union = (p[2:] - p[:2]).prod() + (q[2:] - q[:2]).prod() - intersection
            iou = intersection / union if union else 0.0
            if iou >= best:
                best, ident = iou, key
        if ident is not None:
            target, unit, _ = gt[box["image_id"]][ident]
            used[ident] = float(np.mean(np.abs(p - target)) / unit)
    return used


def diagnostic(detectors):
    gt = defaultdict(dict)
    groups = defaultdict(set)
    for x in read(LABELS)["annotations"]:
        if x["iscrowd"] or not x["num_keypoints"]:
            continue
        group = (
            "small"
            if x["area"] < 32**2
            else ("medium" if x["area"] < 96**2 else "large")
        )
        unit = 1.25 * max(x["bbox"][2] / 192, x["bbox"][3] / 256)
        groups[group].add(x["id"])
        gt[x["image_id"]][x["id"]] = (edges(x["bbox"]), unit, group)
    control = match("compact", gt)
    rows = []
    for det in detectors:
        pred = match(det, gt) if det != "compact" else control
        for group, g in sorted(groups.items()):
            common = sorted(g & control.keys() & pred.keys())

            def stats(vals):
                if not vals:
                    return ["", ""]
                return [float(np.mean(vals)), float(np.percentile(vals, 90))]

            rows.append(
                [
                    det,
                    group,
                    len(g),
                    len(g & pred.keys()),
                    len(common),
                    len((g & pred.keys()) - control.keys()),
                    len((g & control.keys()) - pred.keys()),
                    *stats([pred[k] for k in common]),
                    *stats([pred[k] - control[k] for k in common]),
                ]
            )
    write_csv(
        ROOT / "geometry.csv",
        [
            "detector",
            "area",
            "gt",
            "matched",
            "shared",
            "gained",
            "lost",
            "MAE_px",
            "p90_px",
            "mean_diff_px",
            "p90_diff_px",
        ],
        rows,
    )
