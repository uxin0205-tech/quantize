"""Fit region-wide uniform, dyadic and ternary weight alternatives on CUDA."""

import argparse
import hashlib
import importlib
import math
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from archive import setup_env
from bitstorage import SD4, SD4_TAG, pack
from calibrate import channels, measure
from pack_model import fold_norms, materialize_m04, release
from region_layout import (
    BASE,
    BITS,
    METHODS,
    REGIONS,
    ROOT,
    check_field,
    home,
    inventory,
    read,
    region,
    write,
)
from weight_grid import encode_adaptive, span

LEGACY = ROOT.parent / "yolo/yolo_quantize/src/yolo_quantize"


def original():
    """Read the actual quantizers, without initializing the old Full35 training CLI."""
    pkg = types.ModuleType("_full35")
    pkg.__path__ = [str(LEGACY)]
    sys.modules[pkg.__name__] = pkg
    fmt = importlib.import_module("_full35.weight_quantization")
    qat = importlib.import_module("_full35.qat_weights")
    sd = importlib.import_module("_full35.sd4_encoding").SD4Encoding()
    if tuple(sd.code_map().values()) != SD4:
        raise ValueError("Mismatched original nibble map")
    return fmt, qat, sd


def int_scale(step, shift):
    scaled = step * (2.0**shift)
    fine = scaled <= 127 / 16
    mult = torch.where(
        fine, -(scaled * 16).round().clamp(1, 127), scaled.round().clamp(1, 127)
    )
    unit = torch.where(fine, -mult / 16, mult) * (2.0**-shift)
    return mult.char(), unit


def scale_shift(steps):
    mx = steps.max().item()
    shift = math.floor(math.log2(127 / mx)) if mx else 8
    if not -3 <= shift <= 45:
        raise ValueError(("Unexpected weight exponent", shift, mx))
    return shift


def ternary(fmt, method, w):
    spec = {
        "exact": fmt.ExactTernaryWeightSpec(),
        "paper": fmt.PaperTWNWeightSpec(),
        "filter": fmt.FilterwiseTWNWeightSpec(0.75),
    }[method]
    # Directional SS2D matrices have separate output filters per direction.
    flat = w.flatten(0, 1) if w.ndim == 3 else w.flatten(1)
    result = fmt._quantize_weight(flat, spec)
    code = result.codes.reshape_as(flat).contiguous().char()
    scales = result.scales.view(-1, 1)
    shift = scale_shift(scales)
    mult, scale = int_scale(scales, shift)
    if mult.numel() == 1:
        # One scale per tensor, duplicated per direction for independently indexed kernels.
        n = w.shape[0] if w.ndim == 3 else 1
        mult = mult.expand(n, 1).contiguous()
        code = code.reshape(n, -1)
        scale = scale.expand(n, 1)
    return code, mult, shift, scale


def grid_options(fmt, qat, sd, x, energy, bits, steps):
    dyadic = bits == "sd4"
    spec = (
        fmt.FixedSD4WeightSpec("mse_grid_v1") if dyadic else fmt.UniformWeightSpec(bits)
    )
    start = fmt._quantize_weight(x, spec)
    # Original projection supplies one initial scale per row of the reshaped groups.
    init = start.scales.detach().clone()
    active = x.abs().amax(1) > 0
    init = torch.where(active, init, torch.full_like(init, 2e-8))
    denom = 64 if dyadic else 1
    shift = scale_shift(init / denom)
    if dyadic:
        table = x.new_tensor(sorted(set(SD4)))
        edges = (table[1:] + table[:-1]) / 2

    def snap(scale):
        m, s = int_scale(scale.reshape(-1, 1) / denom, shift)
        if dyadic:
            q = table[torch.bucketize(x / s, edges)]
        else:
            q = (x / s).round().clamp(spec.qmin, spec.qmax)
        err = ((x - q * s).square() * energy).sum(1, keepdim=True)
        return err, q.char(), m, s

    best, q, m, s = snap(init)
    yield "sd4" if dyadic else f"w{bits}", (q, m, shift, s), None
    if not dyadic and bits not in (4, 5):
        return
    start_loss = float(best.sum())
    quant = qat.TrainableWeightFakeQuantizer(
        spec, initial_scales=init.clamp_min(2e-8)
    ).to(x.device)
    quant.set_blend_ratio(1.0)
    optimizer = torch.optim.Adam([quant.scale_parameter], lr=0.025, eps=1e-12)
    norm = (x.square() * energy).sum(1, keepdim=True).clamp_min(1e-16)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = (
                ((quant(x) - x).square() * energy).sum(1, keepdim=True) / norm
            ).sum()
            loss.backward()
        optimizer.step()
        err, newq, newm, news = snap(quant.scale.detach())
        improve = err < best
        best = torch.minimum(best, err)
        q, m, s = [
            torch.where(improve, a, b) for a, b in ((newq, q), (newm, m), (news, s))
        ]
    if not torch.isfinite(best).all() or best.sum().item() > start_loss + 1e-5:
        raise ValueError("Scale fit diverged")
    yield (
        "lssd4" if dyadic else f"lsq{bits}",
        (q, m, shift, s),
        {"initial_sse": start_loss, "final_sse": best.sum().item()},
    )


def coded(tensor, grid, method, sd):
    q, m, shift, s = grid
    width = BITS[method]
    array = q.cpu().numpy()
    dyadic = method in ("sd4", "lssd4")
    if dyadic:
        raw = sd.encode(q, normalized=False).char().cpu().numpy()
    else:
        raw = array
    fields = {
        "stream": pack(raw, width),
        "mult": m.flatten().cpu().numpy().copy(),
        "shift": np.asarray([shift], np.int8),
        "codec": np.array([SD4_TAG if dyadic else width], np.int8),
    }
    check_field(fields, tensor.shape, array)
    approx = (q * s).reshape_as(tensor)
    return fields, approx


def main(tag, steps):
    root = home(tag)
    out = root / "bank"
    if out.exists():
        raise FileExistsError(out)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    root.mkdir(exist_ok=True, parents=True)
    setup_env(tag)
    torch.manual_seed(1219)
    fmt, qat, sd = original()
    header, _, counts = inventory(tag)
    net, digest, _ = release(tag)
    if digest != header["release_or_addon_sha256"]:
        raise ValueError("Source mismatch")
    if tag == "s16":
        if fold_norms(net) != header["folded_bn"]:
            raise ValueError("BN count")
    else:
        materialize_m04(net)
    samples, cal = measure(net, tag, 128, seed=1219, scan_inputs=(tag == "m04"))
    expected = read(ROOT / "runs" / tag / BASE[tag] / "calibration-report.json")[
        "summary"
    ]["calibration"]
    if expected["ids_digest"] != cal["ids_digest"]:
        raise ValueError("Changed calibration subset")
    importance, means = channels(net, samples)
    del samples
    named = dict(net.named_parameters())
    entries = {e["name"]: e for e in header["entries"]}
    candidates = {k: {} for k in METHODS}
    inventory_rows = []

    def put(method, key, fields):
        for suffix, array in fields.items():
            if suffix == "tail" and array.size == 0:
                continue
            name = key + "_" + suffix
            if name in candidates[method] or array.dtype not in (np.int8, np.int16):
                raise TypeError(name)
            candidates[method][name] = array

    print("Starting", tag, "on", torch.cuda.get_device_name(), dict(counts), flush=True)
    for name, e in entries.items():
        zone = region(tag, e)
        if not zone:
            continue
        w = named[name].detach().float().contiguous()
        if list(w.shape) != e["shape"]:
            raise ValueError(name)
        width = span(w, name, tag)
        x = w.view(-1, width)
        a = (
            importance[name].expand_as(w).reshape_as(x).contiguous()
            if name in importance
            else torch.ones_like(x)
        )
        row = {
            "name": name,
            "region": zone,
            "count": w.numel(),
            "width": width,
            "weighted": name in importance,
            "bias_corrected": name in means,
            "methods": {},
        }

        def store(method, grid, fit=None, *, w=w, e=e, name=name, row=row, x=x, a=a):
            fields, approx = coded(w, grid, method, sd)
            put(method, e["key"], fields)
            diff = w - approx
            if name in means:
                bname = name[:-6] + "bias"
                correction = (diff * means[name]).flatten(1).sum(1)
                b = named[bname].detach() + correction
                encoded, _ = encode_adaptive(b, bname, tag, permit_tail=False)
                put(method, entries[bname]["key"], encoded)
            row["methods"][method] = {
                "weighted_sse": (diff.view_as(x).square() * a).sum().item(),
                "codes": fields["stream"].size,
                "scales": fields["mult"].size,
            }
            if fit is not None:
                row["methods"][method].update(fit)

        for bits in (7, 6, 5, 4, "sd4"):
            for method, grid, fit in grid_options(fmt, qat, sd, x, a, bits, steps):
                store(method, grid, fit)
        for method in ("exact", "paper", "filter"):
            store(method, ternary(fmt, method, w))
        if set(row["methods"]) != set(METHODS):
            raise ValueError(name)
        inventory_rows.append(row)
        if len(inventory_rows) % 10 == 0:
            print(len(inventory_rows), name, flush=True)
    if sum(r["count"] for r in inventory_rows) != sum(counts.values()):
        raise ValueError("Unassigned matrix")
    meta = {
        "tag": tag,
        "regions": list(REGIONS[tag]),
        "parameter_count": counts,
        "calibration": cal,
        "steps": steps,
        "adam_lr": 0.025,
        "base_sha256": header["payload_sha256"],
        "source_sha256": digest,
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "reference_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                LEGACY / n
                for n in (
                    "weight_quantization.py",
                    "scaled_codebook.py",
                    "qat_weights.py",
                    "quantizers.py",
                    "sd4_encoding.py",
                )
            ]
        },
        "sha256": {},
    }
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / "bank"
        staging.mkdir()
        for method, arrays in candidates.items():
            file = staging / (method + ".npz")
            np.savez(file, **arrays)
            meta["sha256"][method] = hashlib.sha256(file.read_bytes()).hexdigest()
        write(staging / "calibration.json", inventory_rows)
        write(staging / "bank.json", meta)
        if out.exists():
            raise FileExistsError(out)
        staging.rename(out)
    print(
        "Saved",
        tag,
        len(inventory_rows),
        "matrix tensors",
        list(candidates),
        meta["peak_allocated"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(REGIONS))
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Expected at least one scale update")
    main(args.tag, args.steps)
