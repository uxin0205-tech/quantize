"""M04 with a fixed crop sequence, no detector calls. Each case starts from FP32."""
import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from transition import substitute

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptq import CLIP, RESULTS, ROOT, calibrate, sample, save_new, static_a8, token_a8, weight_

sys.path.insert(0, str(ROOT))
from mamba_part.pose import install_m04, teacher
from roi_stream import local_chips
from run_single_view import file_sha256, pose_chip, video_frames

CASES = ("uniform8", "scan8", "transformer_w8", "static_a8", "lsqplus_a8",
         "token_a8", "mlp88", "mlp68", "combined88", "combined68")


def inputs(args):
    # This is a fixed set of person boxes. Stored joint predictions are never read.
    rows = json.loads(RESULTS.read_text())[:args.frames]
    source = local_chips(video_frames(CLIP, len(rows)), iter(rows), pose_chip)
    mean = torch.tensor([123.675, 116.28, 103.53], device="cuda")[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device="cuda")[:, None, None]
    calibration, evaluation = [], []
    for row, chips in source:
        batch = calibration if row["frame_index"] < args.calibration else evaluation
        for image in chips:
            batch.append(torch.from_numpy(image).permute(2, 0, 1).contiguous())
    if not calibration or not evaluation:
        raise ValueError("Need fixed crops in both frame partitions")

    def normalized(data):
        for chip in data:
            yield ((chip.to(device="cuda", dtype=torch.float32) - mean) / std).unsqueeze(0)
    return calibration, evaluation, normalized


@torch.no_grad()
def transformer(model):
    layers = model.base.head.tokenpose.transformer.layers
    if len(layers) != 4:
        raise ValueError("Expected the four-layer M04 Transformer")
    replaced, changes = set(), {}
    # The folded paths call F.linear directly. Quantize the effective weights once.
    for (kind, i), (w, _) in model.fold_cache.items():
        if kind == "attention":
            original = layers[i][0].fn.fn.to_qkv
        elif kind == "ffn":
            original = layers[i][1].fn.fn.net[0]
        else:
            raise ValueError(kind)
        replaced.add(id(original))
        changes[f"fold.{kind}.{i}"] = weight_(w, 8)
    for name, module in layers.named_modules():
        if isinstance(module, nn.Linear) and id(module) not in replaced:
            changes[name] = weight_(module.weight, 8)
    if not changes:
        raise RuntimeError("No Transformer weights quantized")
    # Invalidate the separate learned-joint cache for attention layer 0.
    model._joint_key = None
    return changes


def capture(net, calibration, normalized, learned):
    m = net.model
    collected, original = defaultdict(list), m.read_head

    def observe(joints, visual):
        collected["j"].append(sample(joints, 17 * 256))
        collected["v"].append(sample(visual, 48 * 256))
        return original(joints, visual)

    m.read_head = observe
    try:
        with torch.no_grad():
            for chip in normalized(calibration):
                net(chip)
    finally:
        m.read_head = original
    if set(collected) != {"j", "v"}:
        raise RuntimeError("M04 reader was not reached")
    return calibrate(collected, learned)


def evaluate(case, rom, calibration, evaluation, normalized):
    net = teacher()
    seed = install_m04(net)
    m = net.model
    info = {"mlp_sha256": seed, "rom": "fp32", "token_mode": "fp32"}
    weights = {}
    combined = case.startswith("combined")
    if case in ("uniform8", "scan8") or combined:
        info.update(substitute(m, "scan8" if combined else case, rom))
    if case == "transformer_w8" or combined:
        weights.update(transformer(m))
    if case.startswith("mlp") or combined:
        weights["local"] = weight_(m.student.local.weight, 6 if case.endswith("68") else 8)
        weights["delta"] = weight_(m.student.delta.weight, 8)
    info["weight_sites"] = len(weights)
    info["weight_elements"] = sum(w["count"] for w in weights.values())
    info["estimated_weight_bytes_with_steps"] = sum(w["estimated_bytes"] for w in weights.values())
    original = m.read_head
    if case in ("static_a8", "lsqplus_a8"):
        params = capture(net, calibration, normalized, case == "lsqplus_a8")
        info["token_mode"] = case
        def static(j, v):
            return original(static_a8(j, params["j"]), static_a8(v, params["v"]))
        m.read_head = static
    elif case == "token_a8" or combined:
        info["token_mode"] = "token_a8"
        def dynamic(j, v):
            return original(token_a8(j), token_a8(v))
        m.read_head = dynamic
    xy, score = [], []
    try:
        with torch.no_grad():
            for chip in normalized(evaluation):
                pred = net(chip)
                xy.append(pred["xy"].detach().cpu().clone())
                score.append(pred["score"].detach().cpu().clone())
    finally:
        m.read_head = original
    xy, score = torch.cat(xy), torch.cat(score)
    if tuple(xy.shape) != (len(evaluation), 17, 2) or score.shape != xy.shape[:2]:
        raise ValueError("Unexpected M04 output")
    if not (torch.isfinite(xy).all() and torch.isfinite(score).all()):
        raise ValueError(f"Non-finite M04 output at {case}")
    return xy, score, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=294)
    p.add_argument("--calibration", type=int, default=16)
    p.add_argument("--rom", type=Path, help="Optional locally generated Scan8 .bin")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not 0 < args.calibration < args.frames <= 294:
        p.error("Use a new output path and 0 < calibration < frames <= 294")
    clip_hash = file_sha256(CLIP)
    receipt = json.loads((ROOT / "yolo_part/bbat_f1/results/runtime.json").read_text())
    if clip_hash != receipt["video_sha256"]:
        raise ValueError("The video must match the fixed crop metadata")
    data = inputs(args)
    metrics = {}
    for case in ["fp32", *dict.fromkeys(args.cases)]:
        print(f"Evaluating M04 {case}", flush=True)
        xy, score, info = evaluate(case, args.rom, *data)
        if case == "fp32":
            base_xy, base_score = xy, score
        distance = torch.linalg.vector_norm(xy - base_xy, dim=-1)
        info.update(mean_crop_px=distance.mean().item(),
                    p95_crop_px=torch.quantile(distance, 0.95).item(),
                    max_crop_px=distance.max().item(),
                    per_joint_mean_crop_px=distance.mean(dim=0).tolist(),
                    score_mae=(score - base_score).abs().mean().item())
        metrics[case] = info
        gc.collect()
    save_new(args.out, {"model": "m04", "video_sha256": clip_hash,
                        "fixed_boxes_sha256": file_sha256(RESULTS), "frames": args.frames,
                        "calibration_frames": args.calibration, "calibration_crops": len(data[0]),
                        "held_out_crops": len(data[1]), "vs_fp32": metrics})


if __name__ == "__main__":
    main()
