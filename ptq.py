"""Shared, in-memory fake quantization for isolated S16 and M04 experiments."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "system"
CLIP = ROOT / "single_view_actshape_f2/data/20230908000001.MP4"
RESULTS = CLIP.with_name("20230908000001_results.json")


def save_new(path, report):
    # No overwriting earlier runs or release assets.
    data = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as out:
        out.write(data + "\n")
    print(data)


@torch.no_grad()
def weight_(weight, bits):
    """Signed W8 or W6, separate step per output, biases untouched."""
    if weight.ndim < 2 or bits not in (6, 8) or weight.dtype != torch.float32:
        raise ValueError((weight.shape, weight.dtype, bits))
    top = 2 ** (bits - 1) - 1
    x = weight.flatten(1)
    peak = x.abs().amax(dim=1, keepdim=True)
    base = torch.where(peak > 0, peak / top, 1.0)
    error = torch.full_like(base, torch.inf)
    chosen = base
    for ratio in (1.0, 0.98, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50):
        step = base * ratio
        y = (x / step).round().clamp(-top - 1, top) * step
        mse = (x - y).square().mean(dim=1, keepdim=True)
        chosen = torch.where(mse < error, step, chosen)
        error = torch.minimum(mse, error)
    y = (x / chosen).round().clamp(-top - 1, top) * chosen
    weight.copy_(y.reshape_as(weight))
    return {"bits": bits, "count": weight.numel(),
            "estimated_bytes": (weight.numel() * bits + 7) // 8 + 4 * weight.shape[0]}


def token_a8(x):
    """One affine range per 256-wide token. Constant rows are exact."""
    if x.ndim != 3 or x.shape[-1] != 256:
        raise ValueError(f"Unexpected token shape {x.shape}")
    low, high = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
    step = ((high - low) / 255).clamp_min(1e-8)
    return ((x - low) / step).round().clamp(0, 255) * step + low


def old_lsq():
    """Load only the two original LSQ+ primitives. No training config or checkpoints."""
    path = ROOT.parent / "yolo/yolo_quantize/src/yolo_quantize/quantizers.py"
    spec = importlib.util.spec_from_file_location("s16_m04_lsq_primitives", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def calibrate(samples, learned):
    """Fit the sampled activation MSE offline. No gradients into the model."""
    primitives = old_lsq() if learned else None
    result = {}
    for key, items in samples.items():
        x = torch.cat(items).detach().to(device="cpu", dtype=torch.float64).clone()
        lo, hi = x.min().item(), x.max().item()
        scale = (hi - lo) / 255
        if not np.isfinite([lo, hi]).all():
            raise ValueError(f"Non-finite calibration at {key}")
        result[key] = (max(scale, 1e-8), lo)
        if scale <= 1e-8 or not learned:
            continue
        q = primitives.LSQPlusActivationQuantizer(
            primitives.LSQPlusSpec(bits=8), initial_scale=scale, initial_offset=lo
        ).double()
        q.initialize_from_range(lo, hi)
        optimizer = torch.optim.Adam([
            {"params": [p for p in q.parameters() if p is not q.offset], "lr": 0.01},
            {"params": [q.offset], "lr": 0.01 * scale},
        ], eps=1e-12)
        best = float("inf")
        for i in range(65):
            optimizer.zero_grad(set_to_none=True)
            loss = (q(x) - x).square().mean()
            if loss.item() < best:
                result[key] = (q.scale.item(), q.offset.item())
                best = loss.item()
            if i < 64:
                loss.backward()
                optimizer.step()
    return result


def static_a8(x, params):
    step, low = params
    return ((x - low) / step).round().clamp(0, 255) * step + low


def sample(x, limit=4096):
    # Fixed, equally spaced positions avoid consuming the entire feature pyramid.
    x = x.detach().reshape(-1)
    stride = max(1, (x.numel() + limit - 1) // limit)
    return x[::stride].cpu().contiguous()
