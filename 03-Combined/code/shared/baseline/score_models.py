"""Compare task metrics after loading all weights from integer storage. Evaluation arithmetic is floating."""

import argparse
import contextlib
import gzip
import io
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from archive import HERE, model, setup_env


@torch.inference_mode()
def people(models, dest, *, records=False):
    from faster_coco_eval import COCO
    from verify_person import coco_person_ap, coco_validation

    observed = []
    with TemporaryDirectory(dir=dest.resolve()) as work:
        loader, validators, expected, split = coco_validation(Path(work), models)
        for batch in loader:
            data = validators[0].preprocess(batch)
            x = data["img"]
            for net, validator in zip(models.values(), validators, strict=True):
                head = net(x, task="detect")["detect"][0]
                for i, pred in enumerate(validator.postprocess(head)):
                    mask = pred["cls"] == 0
                    person = {k: v[mask] for k, v in pred.items()}
                    frame = {
                        k: data[k][i] for k in ("im_file", "ori_shape", "ratio_pad")
                    }
                    frame["imgsz"] = x.shape[2:]
                    validator.pred_to_json(validator.scale_preds(person, frame), frame)
            observed.extend(int(Path(path).stem) for path in batch["im_file"])
            if len(observed) % 1000 == 0:
                print("COCO person", len(observed), flush=True)
        if len(observed) != 5000 or set(observed) != expected:
            raise ValueError("COCO membership changed")
        ground = COCO(str(split.parent / "annotations/instances_val2017.json"))
        result = {}
        for name, validator in zip(models, validators, strict=True):
            if records:
                output = dest / name
                output.mkdir(exist_ok=True)
                with gzip.open(
                    output / "predictions.json.gz", "xt", compresslevel=2
                ) as f:
                    json.dump(
                        {"images": observed, "detections": validator.jdict},
                        f,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
            metrics = coco_person_ap(ground, validator.jdict, observed)
            result[name] = {"images": len(observed), "person_ap": metrics}
            print(name, metrics, flush=True)
        return result


@torch.inference_mode()
def detector(net, split, batch, limit=None):
    from metrics import ap, ball, bat, extract, images_for, rows_for
    from screen import ordered

    sources = images_for(split)
    if limit:
        sources = sources[:limit]
    rows = rows_for(net.pose_head, extract(net, sources, batch))
    if len(rows) != len(sources) or not rows:
        raise ValueError("Input count mismatch")
    scores = {
        "images": len(rows),
        "ball": ball(rows, 0.275),
        "ball_ap": ap(rows, "ball"),
    }
    if split in ("formal-val", "search-val"):
        scores.update(bat=bat(rows), points=ordered(rows), bat_ap=ap(rows, "bat"))
    return scores


@torch.inference_mode()
def pose(models, split, dest):
    from compare import inputs, to_samples
    from research.float_evaluation import build_metric

    loader, coco, expected = inputs(split)
    metrics = {k: build_metric(coco, loader.dataset.metainfo, dest / k) for k in models}
    ids = []
    errors = {k: torch.zeros(4, dtype=torch.float64, device="cuda") for k in models}
    public = next(iter(models.values()))
    start = time.monotonic()
    for i, batch in enumerate(loader):
        data = public.model.base.data_preprocessor(batch, False)
        samples = [s.cpu().to_dict() for s in data["data_samples"]]
        ids.extend(int(s["id"]) for s in samples)
        first = None
        for k, net in models.items():
            x = (
                data
                if net is public
                else net.model.base.data_preprocessor(batch, False)
            )
            y = net(x["inputs"])
            if first is None:
                first = y
            xy, score = y["xy"], y["score"]
            if not (torch.isfinite(xy).all() and torch.isfinite(score).all()):
                raise ValueError(f"Nonfinite at {k}")
            metrics[k].process(
                None, list(to_samples(samples, xy.cpu().numpy(), score.cpu().numpy()))
            )
            gap = (xy - first["xy"]).norm(dim=-1)
            diff = (y["selected"] != first["selected"]).sum()
            errors[k] += torch.stack(
                (
                    gap.sum(),
                    diff,
                    gap[:, 9:11].sum(),
                    (score - first["score"]).abs().sum(),
                )
            )
        if i % 100 == 0:
            print(
                split, len(ids), "crops", round(time.monotonic() - start, 2), flush=True
            )
    if sorted(ids) != expected:
        raise ValueError("Fixed crops changed")
    result = {}
    for k, metric in metrics.items():
        with contextlib.redirect_stdout(io.StringIO()):
            values = metric.compute_metrics(metric.results)
        dist, changed, wrist, ds = (errors[k] / len(ids)).tolist()
        result[k] = {
            "crops": len(ids),
            "images": len(coco.imgs),
            "scores": {key: float(v) * 100 for key, v in values.items()},
            "mean_crop_px": dist / 17,
            "wrists_crop_px": wrist / 2,
            "changed_cells_pct": 100 * changed / 17,
            "confidence_mae": ds / 17,
        }
        print(k, result[k]["scores"]["AP"], "px", dist / 17, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("s16", "m04"))
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    setup_env(args.model)
    nets = {}
    recorded = {}
    for k in args.cases:
        if not k.replace("_", "").isalnum():
            raise ValueError(k)
        name, _, mode = k.partition("__")
        folder = (
            None
            if name in ("fp", "unfolded")
            else HERE / "runs" / args.model / name.removesuffix("_direct")
        )
        net = model(args.model, folder, not k.endswith("_direct"))
        if name == "unfolded":
            from pack_model import materialize_m04

            materialize_m04(net)
        if mode:
            if mode not in ("image", "token"):
                raise ValueError(mode)
            from activation_eval import attach

            recorded[k] = attach(net, mode, args.model)
        nets[k] = net
        print("ready", k, flush=True)
    report = {
        "model": args.model,
        "scope": "integer weight reconstruction in evaluation graph",
        "split": args.split,
        "batch": args.batch if args.model == "s16" else None,
    }
    if args.model == "m04":
        if args.split not in ("dev", "val") or args.cases[0] != "fp" or args.limit:
            raise ValueError("Use FP reference first, complete dev or val split")
        report["results"] = pose(nets, args.split, args.out)
    elif args.split == "coco-person":
        if args.batch != 8 or args.limit:
            raise ValueError("COCO person uses the complete native batch-8 view")
        report["results"] = people(nets, args.out)
    else:
        if args.split not in ("search-val", "formal-val", "dev", "val", "test"):
            raise ValueError(args.split)
        report["results"] = {}
        for k, net in nets.items():
            row = detector(net, args.split, args.batch, args.limit)
            report["results"][k] = row
            print(
                k,
                "ball AP",
                row["ball_ap"]["AP50_95"],
                "F1",
                row["ball"]["f1"],
                "bat AP",
                row.get("bat_ap", {}).get("AP50_95"),
                flush=True,
            )
    if recorded:
        report["activation_probe"] = {
            k: {"modules": len(counts), "calls": counts}
            for k, counts in recorded.items()
        }
    (args.out / "scores.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
