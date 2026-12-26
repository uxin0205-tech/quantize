"""Reusable, fixed development batches. No formal data is used by the search."""

import contextlib
import hashlib
import io
import random
from pathlib import Path

import numpy as np
import torch

from region_layout import ROOT, home, read, write


def person_subset():
    file = home("s16") / "people.json"
    if file.exists():
        return read(file)
    source = ROOT.parent / "mambapose/dataset/coco/annotations/instances_train2017.json"
    data = read(source)
    images = random.Random(1219).sample(
        sorted(data["images"], key=lambda v: v["id"]), 384
    )
    ids = {v["id"] for v in images}
    annotations = [
        {k: v[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}
        for v in data["annotations"]
        if v["category_id"] == 1 and v["image_id"] in ids
    ]
    subset = {
        "images": [
            {k: v[k] for k in ("id", "height", "width", "file_name")} for v in images
        ],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": annotations,
    }
    del data
    with source.open("rb") as f:
        subset["source_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    file.parent.mkdir(parents=True, exist_ok=True)
    write(file, subset)
    return subset


def checksum(ids):
    return hashlib.sha256("\n".join(str(v) for v in ids).encode()).hexdigest()


def collate(items):
    from metrics import batches

    for rows in batches(items, 8):
        pixels = torch.from_numpy(np.stack([r[0] for r in rows])).cuda()
        yield pixels, [(g, r) for _, g, r in rows]


class Baseball:
    def __init__(self):
        from faster_coco_eval import COCO
        from metrics import images_for

        subset = person_subset()
        self.gt = COCO()
        self.gt.dataset = subset
        with contextlib.redirect_stdout(io.StringIO()):
            self.gt.createIndex()
        path = ROOT.parent / "yolo/coco2017/images/train2017"
        self.person = list(
            collate([(path / i["file_name"], None, []) for i in subset["images"]])
        )
        self.ids = []
        for _, meta in self.person:
            for _, r in meta:
                idx = int(Path(r["image"]).stem)
                rec = self.gt.imgs[idx]
                if tuple(r["shape"]) != (rec["height"], rec["width"]):
                    raise ValueError(idx)
                self.ids.append(idx)
        self.ball = list(collate(images_for("search-val")))
        items = [r["image"] for _, m in self.ball for _, r in m]
        if (
            len(set(items)) != 600
            or len(set(self.ids)) != 384
            or set(self.ids) != set(self.gt.imgs)
        ):
            raise ValueError("Unexpected development partition")
        self.data = {
            "bbat": len(items),
            "bbat_ids": checksum(items),
            "person": len(self.ids),
            "person_ids": checksum(self.ids),
            "person_annotations": len(subset["annotations"]),
            "source_sha256": subset["source_sha256"],
        }

    def score(self, net, folder):
        from common import candidates
        from metrics import ap, ball, bat, rows_for
        from screen import ordered
        from verify_person import coco_bbox_ap

        from score_integer import rows_to_units

        def features():
            for x, meta in self.ball:
                yield (
                    [rows_to_units(net(x, tasks=("pose",))["pose"])],
                    [None] * len(meta),
                    meta,
                )

        rows = rows_for(lambda x: x, features())
        b = ball(rows, 0.275)
        t = bat(rows)
        pts = ordered(rows)
        predictions = []
        for x, meta in self.person:
            decoded = rows_to_units(net(x, tasks=("detect",))["detect"]).cpu().numpy()
            for z, (geom, r) in zip(decoded, meta, strict=True):
                idx = int(Path(r["image"]).stem)
                for obj in candidates(z, 0, geom, r["shape"], False, floor=0.001):
                    left, top, right, bottom = obj["bbox"]
                    predictions.append(
                        {
                            "image_id": idx,
                            "category_id": 1,
                            "bbox": [left, top, right - left, bottom - top],
                            "score": obj["confidence"],
                        }
                    )
        person = (
            coco_bbox_ap(self.gt, predictions, self.ids, 1)["AP50_95"]
            if predictions
            else 0.0
        )
        if len(rows) != 600 or pts["visible"] != 964:
            raise ValueError("BBAT coverage")
        return {
            "metrics": {
                "ball_AP": 100 * ap(rows, "ball")["AP50_95"],
                "ball_F1": 100 * b["f1"],
                "bat_AP": 100 * ap(rows, "bat")["AP50_95"],
                "bat_F1": 100 * t["f1"],
                "endpoints": 100 * pts["point10"] / pts["visible"],
                "person_AP": 100 * person,
            },
            "points": pts,
            "ball": b,
            "bat": t,
        }


class Pose:
    def __init__(self):
        from compare import inputs
        from f2_deploy.runtime import _source_api

        _source_api()
        from whole_result.vendor import _setup_vendor

        _setup_vendor(cpu=False)
        from research.float_common import setup

        setup()
        loader, self.gt, expected = inputs("dev")
        self.metainfo = loader.dataset.metainfo
        self.batches = []
        ids = []
        for batch in loader:
            samples = [s.cpu().to_dict() for s in batch["data_samples"]]
            ids.extend(int(s["id"]) for s in samples)
            self.batches.append((torch.stack(batch["inputs"]).cuda().flip(1), samples))
        if sorted(ids) != expected or len(ids) != 1461 or len(self.gt.imgs) != 567:
            raise ValueError("M04 membership")
        self.data = {
            "images": len(self.gt.imgs),
            "crops": len(ids),
            "crop_ids": checksum(ids),
        }

    def score(self, net, folder):
        from compare import to_samples
        from research.float_evaluation import build_metric

        metric = build_metric(self.gt, self.metainfo, folder / "pose")
        for rgb, samples in self.batches:
            y = net(rgb)
            xy = y["xy"].float().cpu().numpy() / 128
            values = y["score"].float().cpu().numpy() / 32768
            metric.process(None, list(to_samples(samples, xy, values)))
        with contextlib.redirect_stdout(io.StringIO()):
            scores = metric.compute_metrics(metric.results)
        counts = net.counts.cpu().tolist()
        return {
            "metrics": {"AP": 100 * float(scores["AP"])},
            "scores": {k: float(v) * 100 for k, v in scores.items()},
            "scans": counts,
            "saturations": sum(c[0] for c in counts),
        }


if __name__ == "__main__":
    data = person_subset()
    print(
        "Person evaluation subset",
        len(data["images"]),
        len(data["annotations"]),
        data["source_sha256"],
    )
