"""Group 06 COCO S16 boxes using the published one-class integer package."""

import argparse
import csv
import importlib
import os
import sys
from collections import defaultdict

import cv2
import torch

from adaptive.machine import require_integer
from adaptive.precision import intermediate
from adaptive.resident_measure import standalone
from adaptive.strict_check import Trace
from score_integer import rows_to_units

from .protocol import PUB, RUN, SYSTEM, read, sha, write
from .runtime import verify_tree
from .system_eval import CMP, HERE, LABELS, lock
from .verified_sass import collect


def coco():
    with (CMP / "results/s16-frames.csv").open(encoding="utf-8-sig") as f:
        frames = {
            int(row["image_id"]): (int(row["H"]), int(row["W"]))
            for row in csv.DictReader(f)
        }
    images = sorted(read(LABELS)["images"], key=lambda item: item["id"])
    if len(images) != 5000 or list(frames) != [v["id"] for v in images]:
        raise ValueError("The official 5000 images or their order changed")
    return images, frames


def camera():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / "mpl"))
    sys.path[:0] = [str(SYSTEM / "experiments/actshape-bat"), str(SYSTEM)]
    from common import candidates
    from run_single_view import rect640_rgb

    return rect640_rgb, candidates


def decode(result, geom, frame, image_id, candidates):
    values = rows_to_units(result.cpu())[0].numpy()
    rows = []
    for p in candidates(values, 0, geom, frame.shape[:2], False, floor=0.25):
        x, y, x2, y2 = p["bbox"]
        rows.append(
            {
                "image_id": image_id,
                "category_id": 1,
                "score": p["confidence"],
                "bbox": [x, y, x2 - x, y2 - y],
            }
        )
    return rows


@torch.inference_mode()
def run(name, probe=False, *, bundle=None):
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    if lock() != read(HERE / "sources.json"):
        raise ValueError("Source mismatch")
    root = PUB / "06-s16" if bundle is None else bundle / "runtime"
    verify_tree(root)
    folder = HERE / "detections" / name
    images, shapes = coco()
    rgb, candidates = camera()
    manifest = sha(root / "SHA256SUMS")
    if bundle is None:
        original = read(RUN / "s16/reduction.json")["models"][name]
    else:
        evidence = read(bundle / "model.json")
        if evidence["profile"] != name or evidence["manifest"] != manifest:
            raise ValueError("Wrong experimental S16 bundle")
        original = evidence["reduction"]
    spec = read(root / "fixtures.json")
    model_file = root / "models" / (spec["profiles"][name]["weight"] + ".qms")
    if spec["tag"] != "s16" or original["removed_parameters"] != 60909:
        raise ValueError("Single-class S16 required")
    signature = {
        "profile": name,
        "source": sha(HERE / "sources.json"),
        "manifest": manifest,
        "qms": sha(model_file),
        "bytes": model_file.stat().st_size,
        "batch": 1,
        "threshold": 0.25,
    }
    by_shape = defaultdict(list)
    for item in images:
        by_shape[shapes[item["id"]]].append(item)
    if probe:
        sample = list(by_shape.items())[:2]
        by_shape = {dim: group[:2] for dim, group in sample}
    trace = Trace(intermediate)
    detections = {}
    kernels = set()
    proofs = {}
    audited = {}
    with standalone(root) as api:
        cli = importlib.import_module("stream_infer")
        with trace.capture(), api.IntegersOnly():
            net = cli.load_model(name, root)
        loaded = set(trace.seen)
        for dim, group in by_shape.items():
            key = f"{dim[0]}x{dim[1]}"
            path = folder / "shapes" / (key + ".json")
            ids = [item["id"] for item in group]
            if path.is_file() and not probe:
                record = read(path)
                if record["identity"] != signature or record["ids"] != ids:
                    raise ValueError("Changed detector or frame set")
                require_integer(record["machine"]["binaries"])
            else:
                per_image = []
                with trace.capture():
                    for i, item in enumerate(group):
                        frame = cv2.imread(
                            str(LABELS.parents[1] / "val2017" / item["file_name"])
                        )
                        if frame is None or frame.shape[:2] != (
                            item["height"],
                            item["width"],
                        ):
                            raise ValueError(("Unreadable COCO image", item["id"]))
                        pixels, geom = rgb(frame)
                        if pixels.shape[1:] != dim:
                            raise ValueError(
                                (
                                    "Camera differs from system",
                                    item["id"],
                                    dim,
                                    pixels.shape,
                                )
                            )
                        with api.IntegersOnly():
                            result = net(torch.from_numpy(pixels).cuda()[None])
                        per_image.append(
                            decode(
                                result["detect"], geom, frame, item["id"], candidates
                            )
                        )
                        if (i + 1) % 200 == 0:
                            print(name, key, i + 1, len(group), flush=True)
                # Reuse audited binaries only by exact cubin hash. Preserve
                # the complete opcode ledger in each independent shape shard.
                used = trace.seen | loaded
                fresh = used - audited.keys()
                if not trace.seen:
                    raise ValueError("Empty GPU trace")
                if fresh:
                    report = collect(
                        {k: trace.ir[k] for k in fresh},
                        {k: trace.binaries[k] for k in fresh},
                    )
                    require_integer(report["binaries"])
                    audited.update(report["binaries"])
                machine = {"binaries": {k: audited[k] for k in sorted(used)}}
                record = {
                    "identity": signature,
                    "ids": ids,
                    "predictions": per_image,
                    "machine": machine,
                }
                if not probe:
                    write(path, record)
            kernels.update(record["machine"]["binaries"])
            detections.update(zip(ids, record["predictions"], strict=True))
            if not probe:
                proofs[key] = sha(path)
            print(name, key, len(detections), len(kernels), flush=True)
    if probe:
        return
    if set(detections) != set(shapes):
        raise ValueError("Missing detections")
    rows = [r for item in images for r in detections[item["id"]]]
    write(folder / "boxes.json", rows)
    write(
        folder / "proof.json",
        {
            **signature,
            "images": len(images),
            "boxes": len(rows),
            "with_fp_opcode": 0,
            "kernels": len(kernels),
            "shapes": proofs,
            "boxes_sha256": sha(folder / "boxes.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=("w8", "compact", "balanced", "research"))
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    run(args.profile, args.probe)
