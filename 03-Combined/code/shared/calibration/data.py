"""Source-balanced S16 calibration. Only development partitions may be evaluated here."""

import hashlib
import math
import random
from collections import defaultdict

import numpy as np
import torch

from region_dev import Baseball, checksum, collate, person_subset
from region_layout import ROOT, home, read, write
from score_integer import rows_to_units

SEED = 1220


def study(tag):
    return home(tag).parent / "adaptive"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def person_boxes(path):
    """Convert YOLO person rows to normalized xyxy, preserving annotation order."""
    boxes = []
    for line, row in enumerate(path.read_text().splitlines(), start=1):
        fields = row.split()
        if not fields or int(fields[0]) != 0:
            continue
        coords = list(map(float, fields[1:]))
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in coords):
            raise ValueError(f"{path.name}:{line} invalid normalized coordinates")
        if len(coords) == 4:
            x, y, w, h = coords
            corners = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[::2], coords[1::2]
            corners = [min(xs), min(ys), max(xs), max(ys)]
        else:
            raise ValueError(f"{path.name}:{line} malformed person annotation")
        if corners[0] >= corners[2] or corners[1] >= corners[3]:
            raise ValueError(f"{path.name}:{line} empty person box")
        boxes.append(corners)
    return boxes


def train_sources(n=128, seed=SEED):
    from metrics import images_for
    from shared import group, negative_dev, training

    rng = random.Random(seed)
    groups = defaultdict(list)
    for record in training():
        groups[group(record[0].name)].append(record)
    bbat = [rng.choice(groups[k]) for k in rng.sample(sorted(groups), n)]
    mlb = images_for("train")
    if len(mlb) != 2195:
        raise ValueError("MLB train membership")
    seen = {p.name for p, _, _ in mlb}
    for split in ("dev", "val", "A", "B", "test"):
        if any(p.name in seen for p, _, _ in images_for(split)):
            raise ValueError("MLB split overlap")
    mlb = rng.sample(mlb, n)
    root = ROOT.parent / "yolo/coco2017"
    reserved = {x["file_name"] for x in person_subset()["images"]}
    reserved.update(p.name for p, _, _ in negative_dev())
    paths = sorted((root / "labels/train2017").glob("*.txt"))
    rng.shuffle(paths)
    people = []
    for p in paths:
        name = p.stem + ".jpg"
        if name in reserved:
            continue
        boxes = person_boxes(p)
        if boxes:
            people.append((root / "images/train2017" / name, None, boxes))
        if len(people) == n:
            break
    if len(people) != n:
        raise ValueError("COCO train sample")
    return {"bbat": bbat, "mlb": mlb, "person": people}


def targets(domain, meta):
    """Map image-space labels into the actual padded network-input space."""
    points, sides = [], []
    for (rx, ry, left, top), rec in meta:
        h, w = rec["shape"]
        objects = []
        for x0, y0, x1, y1 in rec["balls"]:
            if domain == "person":
                x0, y0, x1, y1 = x0 * w, y0 * h, x1 * w, y1 * h
            u, v = rx * (x1 - x0), ry * (y1 - y0)
            objects.append(
                ((x0 + x1) * rx / 2 + left, (y0 + y1) * ry / 2 + top, u, v, 0)
            )
            sides.append(math.sqrt(max(0, u * v)))
        for box, ends in rec["bats"]:
            x0, y0, x1, y1 = box
            objects.append(
                (
                    (x0 + x1) * rx / 2 + left,
                    (y0 + y1) * ry / 2 + top,
                    rx * (x1 - x0),
                    ry * (y1 - y0),
                    1,
                )
            )
            for x, y, visible in ends:
                if visible > 0:
                    objects.append((x * rx + left, y * ry + top, 8, 8, 2))
        points.append(objects)
    return points, sides


def batches_for(domain, items):
    from metrics import batches

    for rows in batches(items, 8):
        pixels = np.stack([row[0] for row in rows])
        meta = [(g, r) for _, g, r in rows]
        boxes, sides = targets(domain, meta)
        yield torch.from_numpy(pixels).cuda(), boxes, sides


def audit_sources(items, n, seed):
    from shared import group

    files = [r[0] for rows in items.values() for r in rows]
    hashes = [digest(p) for p in files]
    if len(set(hashes)) != 3 * n:
        raise ValueError("Repeated calibration image")
    return {
        "seed": seed,
        "per_domain": n,
        "sources": {d: [r[0].name for r in rows] for d, rows in items.items()},
        "bbat_groups": len({group(p.name) for p, _, _ in items["bbat"]}),
        "image_digest": checksum(hashes),
        "label_digest": checksum(
            [
                digest(l) if l else repr(boxes)
                for rows in items.values()
                for _, l, boxes in rows
            ]
        ),
    }


def score_ball(net, batches):
    from metrics import ap, ball, rows_for

    def outputs():
        for x, meta in batches:
            y = rows_to_units(net(x, tasks=("pose",))["pose"])
            yield [y], [None] * len(meta), meta

    rows = rows_for(lambda x: x, outputs())
    info = ball(rows, 0.275)
    return {
        "mlb_AP": ap(rows, "ball")["AP50_95"] * 100,
        "mlb_F1": info["f1"] * 100,
    }, info


class CrossDomain(Baseball):
    def __init__(self):
        from metrics import images_for

        super().__init__()
        self.mlb = list(collate(images_for("dev")))
        names = [r["image"] for _, meta in self.mlb for _, r in meta]
        if len(names) != 256 or len(set(names)) != 256:
            raise ValueError("MLB membership")
        self.data.update(mlb=len(names), mlb_ids=checksum(names))

    def score(self, net, folder):
        record = super().score(net, folder)
        value, info = score_ball(net, self.mlb)
        if info["images"] != 256 or info["gt"] != 256:
            raise ValueError("MLB dev")
        record["metrics"].update(value)
        record["mlb"] = info
        return record


def inputs_manifest(n=128, seed=SEED):
    root = study("s16")
    dest = root / "input-v2"
    dest.mkdir(exist_ok=True, parents=True)
    items = train_sources(n, seed)
    file = dest / f"input_{n}_{seed}.json"
    record = audit_sources(items, n, seed)
    previous = root / file.name
    if previous.is_file():
        # Never silently mix different images with an archived calibration.
        prior = read(previous)
        if any(prior[k] != v for k, v in record.items() if k != "label_digest"):
            raise ValueError("Archived calibration population changed")
    record["person_format"] = "YOLO xywh or polygon envelope, v2"
    record["person_files"] = checksum(
        [
            digest(ROOT.parent / "yolo/coco2017/labels/train2017" / (p.stem + ".txt"))
            for p, _, _ in items["person"]
        ]
    )
    if file.is_file():
        if read(file) != record:
            raise ValueError("Calibration data changed")
    else:
        write(file, record)
    return items, record
