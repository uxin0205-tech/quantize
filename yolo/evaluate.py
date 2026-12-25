"""S16 detector only. Report prediction drift on the same frames for every variant."""
import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptq import CLIP, ROOT, calibrate, sample, save_new, static_a8, weight_

sys.path[:0] = [str(ROOT / "yolo_part"), str(ROOT)]
from compact import cv2, load_compact, release_checkpoint
from common import folders, iou, make_camera
from predict import decoded_frame, operating_point, schedule_for
from run_single_view import LAB, lab_module, video_frames

CASES = ("delta_w8", "body_w8", "body_w6", "body_w8_a8", "body_w8_lsqplus")
CATEGORIES = ("persons", "balls", "bats")


def inputs(args):
    for index, frame in video_frames(args.video, args.frames):
        yield f"clip/{index}", frame, index < args.calibration
    if args.bbat:
        root, _ = folders("formal-val")
        data = ROOT / "yolo_part/bbat_f1/results/stability.json"
        for row in json.loads(data.read_text())["removed"]:
            image = cv2.imread(str(root / row["image"]))
            if image is None:
                raise FileNotFoundError(row["image"])
            yield "bbat/" + row["image"], image, False


@torch.no_grad()
def configure(model, case):
    changed = {}
    if case == "fp32":
        return changed
    if case == "delta_w8":
        # S16 already contains the update. Replace just its contribution once.
        panel = json.loads((ROOT / "yolo_part/bbat_f1/results/panel.json").read_text())
        vec = panel["controls"]["s16-1.0-1.5"]["layers"]["1"]["0"]
        w = model.pose_head.one2one_cv3[1][-1].weight[0]
        d = w.new_tensor(vec[:-1]).reshape_as(w)
        q = d.clone().reshape(1, -1)
        changed["stride16_ball_delta"] = weight_(q, 8)
        w.add_(q.reshape_as(w) - d)
        return changed
    # Restrict the change to graph layers 0..22. Leave the full head at 23 alone.
    layers = model.trunk_layers
    if len(layers) != 23:
        raise ValueError("Expected the S16 graph with heads at index 23")
    seen = set()
    for i, layer in enumerate(layers):
        for name, mod in layer.named_modules():
            if not isinstance(mod, nn.Conv2d) or id(mod.weight) in seen:
                continue
            seen.add(id(mod.weight))
            bits = 6 if case == "body_w6" and i and "attn" not in name.lower() else 8
            changed[f"{i}.{name}"] = weight_(mod.weight, bits)
    if not changed:
        raise RuntimeError("No S16 convolutions found")
    return changed


def activations(model, observe, params):
    handles = []
    # Stage9 uses qSiLU. Give aliased, stateless activation leaves independent observers.
    from activation_lab.activations import ShiftPiecewiseQuadraticSiLU

    seen = set()
    for i, layer in enumerate(model.trunk_layers):
        for name, mod in list(layer.named_modules(remove_duplicate=False)):
            if not isinstance(mod, ShiftPiecewiseQuadraticSiLU):
                continue
            if id(mod) in seen:
                parent, _, leaf = name.rpartition(".")
                mod = ShiftPiecewiseQuadraticSiLU(mod.profile).eval()
                setattr(layer.get_submodule(parent), leaf, mod)
            seen.add(id(mod))
            key = f"{i}.{name}"
            def apply(_module, _inputs, output, site=key):
                if observe is not None:
                    observe[site].append(sample(output))
                    return output
                return static_a8(output, params[site])
            handles.append(mod.register_forward_hook(apply))
    if not handles:
        raise RuntimeError("No S16 qSiLU blocks found")
    return handles


def run(args, case, path, predict, threshold, camera, lab):
    net = load_compact(path).requires_grad_(False)
    changes = configure(net, case)
    params, handles, result = {}, [], {}
    if case in ("body_w8_a8", "body_w8_lsqplus"):
        observed = defaultdict(list)
        handles = activations(net, observed, None)
        try:
            with torch.no_grad():
                for _, frame in video_frames(args.video, args.calibration):
                    predict(net, camera(frame)[0], ball_floor=threshold)
        finally:
            for h in handles:
                h.remove()
        if not observed:
            raise RuntimeError("The S16 qSiLU observers never ran")
        params = calibrate(observed, learned=case.endswith("lsqplus"))
        handles = activations(net, None, params)
    try:
        with torch.inference_mode():
            for key, frame, skip in inputs(args):
                if skip:
                    continue
                x, geo = camera(frame)
                outputs, _ = predict(net, x, ball_floor=threshold)
                result[key] = decoded_frame(len(result), frame, outputs, geo, lab,
                                            ball_threshold=threshold)
    finally:
        for h in handles:
            h.remove()
    if not result:
        raise ValueError("No held-out frames")
    info = {"weight_sites": len(changes), "activation_sites": len(params),
            "weight_elements": sum(x["count"] for x in changes.values()),
            "estimated_weight_bytes_with_steps": sum(x["estimated_bytes"] for x in changes.values())}
    return result, info


def difference(base, predicted, key):
    # One-to-one matching against FP32, not ground-truth detections.
    removed = added = matched = 0
    overlaps, confidence, endpoint = [], [], []
    for frame, row in base.items():
        a, b = row[key], predicted[frame][key]
        pairs = sorted(((float(iou(x["bbox"], y["bbox"])), i, j)
                        for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
        left, right = set(), set()
        for value, i, j in pairs:
            if value < 0.5 or i in left or j in right:
                continue
            left.add(i)
            right.add(j)
            overlaps.append(value)
            confidence.append(abs(float(a[i]["confidence"]) - float(b[j]["confidence"])))
            if key == "bats":
                pa = np.asarray(a[i]["keypoints"])[:, :2]
                pb = np.asarray(b[j]["keypoints"])[:, :2]
                endpoint.extend(np.linalg.norm(pa - pb, axis=1).tolist())
        matched += len(left)
        removed += len(a) - len(left)
        added += len(b) - len(right)
    return {"fp32": matched + removed, "candidate": matched + added,
            "matched": matched, "removed": removed, "added": added,
            "mean_iou": float(np.mean(overlaps)) if overlaps else None,
            "confidence_mae": float(np.mean(confidence)) if confidence else None,
            "bat_endpoint_px": float(np.mean(endpoint)) if endpoint else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=CLIP)
    p.add_argument("--frames", type=int, default=294)
    p.add_argument("--calibration", type=int, default=16)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--bbat", action="store_true", help="Also check the two S16 regression images")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not 0 < args.calibration < args.frames:
        p.error("Use a new output path and 0 < calibration < frames")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    tag, path, digest = release_checkpoint("s16")
    threshold, correction = operating_point(tag, digest)
    if tag != "s16" or threshold != 0.275 or correction is not None:
        raise ValueError("Expected unchanged S16 thresholds")
    _, predict = schedule_for(tag, "sparse")
    camera, lab = make_camera(640), lab_module(LAB)
    metrics = {}
    for case in ["fp32", *dict.fromkeys(args.cases)]:
        print(f"Evaluating S16 {case}", flush=True)
        rows, info = run(args, case, path, predict, threshold, camera, lab)
        if case == "fp32":
            base = rows
        if rows.keys() != base.keys():
            raise ValueError("Frame identities changed")
        for group in ("clip", "bbat"):
            subset = {k: v for k, v in base.items() if k.startswith(group + "/")}
            if subset:
                info[group] = {"frames": len(subset),
                               **{k: difference(subset, rows, k) for k in CATEGORIES}}
        metrics[case] = info
        gc.collect()
    save_new(args.out, {"model": tag, "sha256": digest, "video": str(args.video),
                        "calibration_frames": args.calibration, "vs_fp32": metrics})


if __name__ == "__main__":
    main()
