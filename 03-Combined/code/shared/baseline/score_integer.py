"""Scoring boundary. Integer inference is complete before converting outputs for the dataset evaluator."""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from archive import HERE, setup_env


def rows_to_units(x):
    if x.dtype != torch.int16:
        raise TypeError(x.dtype)
    y = x.float()
    y[..., :4] /= 16
    y[..., 4] /= 32768
    if y.shape[-1] == 12:
        for i in (6, 9):
            y[..., i : i + 2] /= 16
            y[..., i + 2] /= 32768
    return y


class PersonView:
    detect_head = SimpleNamespace(end2end=True)

    def __init__(self, net):
        self.net = net
        self.detect_names = {i: str(i) for i in range(80)}

    def __call__(self, x, task):
        assert task == "detect"
        pixels = (x * 255).round().byte()
        return {
            "detect": [rows_to_units(self.net(pixels, tasks=("detect",))["detect"])]
        }


@torch.inference_mode()
def s16(net, args):
    from metrics import ap, ball, bat, batches, images_for, rows_for
    from screen import ordered

    if args.split == "coco-person":
        if args.limit or args.batch != 8:
            raise ValueError("Use complete COCO val2017")
        from score_models import people

        if args.integer_only:
            return people({"integer": PersonView(net)}, args.out)
        from archive import model

        return people({"fp": model("s16"), "integer": PersonView(net)}, args.out)
    if args.split not in ("search-val", "formal-val", "test", "dev", "val", "A", "B"):
        raise ValueError(args.split)
    items = images_for(args.split)[: args.limit]
    start = time.monotonic()

    def features():
        count = 0
        for batch in batches(items, args.batch):
            pixels = torch.from_numpy(np.stack([r[0] for r in batch])).cuda()
            output = net(pixels, tasks=("pose",))["pose"]
            pose = rows_to_units(output)
            # rows_for ignores the COCO predictions in a BBAT-only run.
            yield [pose], [None] * len(batch), [(g, r) for _, g, r in batch]
            count += len(batch)
            if count % 80 == 0:
                print(count, "images", round(time.monotonic() - start, 2), flush=True)

    rows = rows_for(lambda x: x, features())
    if len(rows) != len(items) or not rows:
        raise ValueError("Mismatched input count")
    scores = {
        "images": len(rows),
        "ball": ball(rows, 0.275),
        "ball_ap": ap(rows, "ball"),
    }
    if args.split in ("search-val", "formal-val"):
        scores.update(bat=bat(rows), points=ordered(rows), bat_ap=ap(rows, "bat"))
    return scores


@torch.inference_mode()
def m04(net, args):
    from compare import inputs, to_samples
    from f2_deploy.runtime import _source_api

    _source_api()
    from whole_result.vendor import _setup_vendor

    _setup_vendor(cpu=False)
    from research.float_common import setup
    from research.float_evaluation import build_metric

    if args.split not in ("dev", "val") or args.limit:
        raise ValueError("M04 requires the complete dev or val split")
    setup()
    loader, coco, expected = inputs(args.split)
    metrics = build_metric(coco, loader.dataset.metainfo, args.out / "integer")
    ids = []
    start = time.monotonic()
    for i, batch in enumerate(loader):
        samples = [s.cpu().to_dict() for s in batch["data_samples"]]
        ids.extend(int(s["id"]) for s in samples)
        # TopdownAffine returns BGR bytes. The model normalizes RGB in fixed point.
        rgb = torch.stack(batch["inputs"]).cuda().flip(1)
        y = net(rgb)
        if y["xy"].dtype != torch.int16 or y["score"].dtype != torch.int16:
            raise TypeError("Unexpected network output")
        xy = y["xy"].float().cpu().numpy() / 128
        scores = y["score"].float().cpu().numpy() / 32768
        metrics.process(None, list(to_samples(samples, xy, scores)))
        if i % 100 == 0:
            print(
                args.split,
                len(ids),
                "crops",
                round(time.monotonic() - start, 2),
                "scan saturation",
                net.counts[:, 0].tolist(),
                flush=True,
            )
    if sorted(ids) != expected:
        raise ValueError("Fixed crops changed")
    with contextlib.redirect_stdout(io.StringIO()):
        stats = metrics.compute_metrics(metrics.results)
    return {
        "crops": len(ids),
        "images": len(coco.imgs),
        "scores": {k: float(v) * 100 for k, v in stats.items()},
        "scan_saturations_updates": net.counts.tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    p.add_argument("case")
    p.add_argument("--split", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--integer-only",
        action="store_true",
        help="Skip the paired COCO person FP control",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    setup_env(args.tag)
    start = time.monotonic()
    if args.tag == "s16":
        from s16_integer import S16

        net = S16(HERE / "runs/s16" / args.case)
        result = s16(net, args)
    else:
        from m04_integer import M04

        net = M04(HERE / "runs/m04" / args.case)
        result = m04(net, args)
    report = {
        "model": args.tag,
        "case": args.case,
        "scope": "integer network including output decode",
        "split": args.split,
        "results": result,
        "elapsed_including_io_and_evaluation": time.monotonic() - start,
    }
    (args.out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
