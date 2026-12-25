"""GPU calibration and integer-only parameter export, one release model per invocation.

This is a parameter archive. It contains neither a serialized FP32 model nor
an executable inference graph. Quantization error is a local proxy only.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "system"
sys.path.insert(0, str(ROOT))


def fold_norms(net):
    """Fuse an evaluation Conv+BatchNorm pair before selecting the integer grid."""
    count = 0
    for layer in list(net.modules()):
        bn = getattr(layer, "bn", None)
        if isinstance(bn, torch.nn.BatchNorm2d):
            if not isinstance(layer.conv, torch.nn.Conv2d):
                raise TypeError(type(layer.conv))
            layer.conv = torch.nn.utils.fuse_conv_bn_eval(
                layer.conv, bn
            ).requires_grad_(False)
            layer.bn = torch.nn.Identity()
            count += 1
    if not count or any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules()):
        raise ValueError("Incomplete normalization folding")
    return count


def release(tag):
    if tag == "s16":
        sys.path.insert(0, str(ROOT / "yolo_part"))
        from compact import load_compact, release_checkpoint

        _, path, digest = release_checkpoint("s16")
        net = load_compact(path).requires_grad_(False)
        expected = 19891680
    else:
        from mamba_part.pose import install_m04, teacher

        net = teacher()
        digest = install_m04(net)
        expected = 13148541
    actual = sum(p.numel() for p in net.parameters())
    if actual != expected:
        raise ValueError(f"Unexpected {tag} release parameter count {actual}")
    if not next(net.parameters()).is_cuda:
        raise RuntimeError("Release is not on CUDA")
    return net.eval(), digest, expected


@torch.no_grad()
def materialize_m04(net):
    """Remove cached FP linear projections, retain corrected live biases once.

    Every projection wrapper has its original norm and linear path for an
    uncached key. This also puts calibration after the norm, not before it.
    """
    from impact.common import sites

    m = net.model
    if (
        len(m.projection_cache) != 14
        or len(m.fold_cache) != 2
        or len(m.impact_cache) != 6
    ):
        raise ValueError("Unrecognized M04 projection or activation cache")
    m.projection_cache.clear()
    m.fold_cache.clear()
    m._joint_key = None
    available = dict(m.named_modules())
    targets = {r["path"]: r["linear"] for r in sites()}
    for path, item in list(m.impact_cache.items()):
        if path not in available:
            if ".transformer.layers.4." not in path:
                raise ValueError(path)
            del m.impact_cache[path]  # M04 removes the final transformer pair
            continue
        target = available[targets[path]].bias
        target.copy_(item["bias"])
        item["bias"] = target
    if len(m.impact_cache) != 5:
        raise ValueError("Incomplete impact bias binding")
    check_nested(net, "m04")


def check_nested(net, tag):
    ids = {id(t) for _, _, t in collect(net, tag)}

    def check(obj, name):
        if id(obj) in ids:
            return
        if isinstance(obj, torch.Tensor):
            if name.endswith(
                (".last_weights_int", ".last_centered_q", ".num_batches_tracked")
            ):
                return
            raise ValueError("Unexported tensor " + name)
        if isinstance(obj, (list, dict, tuple)):
            ids.add(id(obj))
            for k, v in obj.items() if isinstance(obj, dict) else enumerate(obj):
                check(v, f"{name}.{k}")

    for name, mod in net.named_modules():
        for attr, value in vars(mod).items():
            check(value, f"{name}.{attr}")


def collect(net, tag):
    # Do not serialize a module object. Include named buffers and the direct
    # tensor attributes used by the standalone release heads as well.
    seen = set()
    for kind, entries in (
        ("parameter", net.named_parameters()),
        ("buffer", net.named_buffers()),
    ):
        for name, tensor in entries:
            if id(tensor) in seen or name.endswith("num_batches_tracked"):
                continue
            seen.add(id(tensor))
            yield kind, name, tensor
    for prefix, mod in net.named_modules():
        for key, value in vars(mod).items():
            if key in ("last_weights_int", "last_centered_q", "_joint_qkv"):
                continue  # input-dependent attention diagnostics, not parameters
            if isinstance(value, torch.Tensor) and id(value) not in seen:
                seen.add(id(value))
                yield "attribute", ".".join(filter(None, (prefix, key))), value
    if tag == "m04":
        for (kind, i), pair in sorted(net.model.fold_cache.items()):
            for item, tensor in zip(("weight", "bias"), pair, strict=True):
                if tensor is not None and id(tensor) not in seen:
                    seen.add(id(tensor))
                    yield "fold", f"{kind}.{i}.{item}", tensor


def choose(x, top, peak):
    # One integer right shift per tensor and one signed-byte multiplier per
    # output row. Fit the step against actual values, including clipped codes.
    shift = math.floor(math.log2(top * 127 / peak)) if peak else 0
    if not -60 <= shift <= 60:
        raise ValueError("Unsupported input range")
    z = x * (2.0**shift)
    ideal = z.abs().amax(dim=1, keepdim=True) / top
    error = torch.full_like(ideal, torch.inf)
    mult = torch.ones_like(ideal)
    for ratio in (1.0, 0.98, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
        for candidate in ((ideal * ratio).floor(), (ideal * ratio).ceil()):
            m = candidate.clamp(1, 127)
            codes = (z / m).round().clamp(-top - 1, top)
            sse = ((z - codes * m) ** 2).sum(dim=1, keepdim=True)
            mult = torch.where(sse < error, m, mult)
            error = torch.minimum(error, sse)
    q = (z / mult).round().clamp(-top - 1, top)
    return q, mult, shift, error * (2.0 ** (-2 * shift))


def encode(tensor, tolerance):
    if tensor.is_complex():
        raise TypeError("Complex parameters are not supported")
    if not tensor.numel():
        return {"raw": np.empty(tuple(tensor.shape), dtype=np.int8)}, {"int16": 0}
    if not tensor.is_floating_point():
        x = tensor.cpu().numpy()
        lo, hi = int(x.min()), int(x.max())
        if lo >= 0 and 127 < hi <= 255:
            return {"u8": (x.astype(np.int32) - 128).astype(np.int8)}, {"int16": 0}
        if lo >= 0 and 32767 < hi <= 65535:
            return {"u16": (x.astype(np.int32) - 32768).astype(np.int16)}, {
                "int16": x.size
            }
        if lo < -32768 or hi > 32767:
            raise ValueError(f"Non-floating constant outside INT16 [{lo}, {hi}]")
        wide = lo < -128 or hi > 127
        return {"raw": x.astype(np.int16 if wide else np.int8)}, {
            "int16": int(wide) * x.size
        }
    rows = tensor.shape[0] if tensor.ndim >= 2 else 1
    x = tensor.detach().to(device="cuda", dtype=torch.float32).reshape(rows, -1)
    peak = x.abs().max().item()
    if not math.isfinite(peak):
        raise ValueError("Non-finite model tensor")
    q8, m8, f8, e8 = choose(x, 127, peak)
    energy = x.square().sum(dim=1, keepdim=True)
    suspect = e8 > tolerance**2 * energy
    # Keep the sign of the multiplier as the width flag. Promotions require
    # a measured reduction of at least 4x in the row's relative L2 error.
    wide = torch.zeros_like(suspect)
    f16 = 0
    q16 = torch.empty((0, x.shape[1]), device=x.device, dtype=torch.int16)
    error = e8.clone()
    if suspect.any().item():
        ids = torch.where(suspect.flatten())[0]
        sub = x[ids]
        extra, m16, f16, e16 = choose(sub, 32767, sub.abs().max().item())
        take = (16 * e16 <= e8[ids]).flatten()
        chosen = ids[take]
        wide[chosen] = True
        m8[chosen] = -m16[take]
        error[chosen] = e16[take]
        q16 = extra[take].short()
    payload = {
        "shift": np.array([f8, f16], dtype=np.int8),
        "mult": m8.flatten().char().cpu().numpy(),
        "q8": q8[~wide.flatten()].char().cpu().numpy(),
        "q16": q16.cpu().numpy(),
    }
    denom = max(energy.sum().item(), 1e-30)
    stats = {
        "int16": q16.numel(),
        "rows": rows,
        "initial_relative_l2": math.sqrt(e8.sum().item() / denom),
        "relative_l2": math.sqrt(error.sum().item() / denom),
        "above_target_rows": int((error > tolerance**2 * energy).sum().item()),
    }
    return payload, stats


def verify_archive(path, arrays):
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != set(arrays):
            raise ValueError("Parameter keys changed")
        for k, expected in arrays.items():
            got = stored[k]
            if got.dtype not in (np.dtype("i1"), np.dtype("<i2")):
                raise TypeError(f"Invalid deployment dtype at {k}: {got.dtype}")
            if got.dtype != expected.dtype or not np.array_equal(got, expected):
                raise ValueError(f"Readback mismatch at {k}")


def fixed_rom(net, path):
    from scan_study.portable import blocks
    from transition import SHAPES, SOURCES

    tables = [op._transition_nodes for op in blocks(net.model).values()]
    if [tuple(t.shape) for t in tables] != SHAPES:
        raise ValueError("Mismatched direct ROM shape")
    for t, digest in zip(tables, SOURCES, strict=True):
        if (
            hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            != digest
        ):
            raise ValueError("Mismatched E-1 source")
    data = path.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "5190a6867e1466539307e55adcf6f79ef3a3ef2ae21d30e9a9c3f0394616ae23"
    ):
        raise ValueError("Expected integer E-1 generated by mambapose/integer.cjs")
    return tables, np.frombuffer(data, dtype=np.int8)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("s16", "m04"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rom", type=Path)
    parser.add_argument(
        "--fold", action="store_true", help="Merge S16 Conv and BatchNorm"
    )
    parser.add_argument(
        "--strategy", choices=("row", "uniform", "adaptive", "response"), default="row"
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--no-tail", action="store_true")
    parser.add_argument("--correct-bias", action="store_true")
    parser.add_argument("--allowance", type=float, default=0)
    parser.add_argument("--fixed-depth", type=int, choices=(4, 6, 7), default=None)
    parser.add_argument(
        "--shuffle-seed", type=int, help="Within-tensor precision permutation control"
    )
    parser.add_argument(
        "--scan-inputs",
        action="store_true",
        help="Calibrate M04 directional projections",
    )
    parser.add_argument("--row-tolerance", type=float, default=0.02)
    args = parser.parse_args()
    if args.shuffle_seed is not None and not args.allowance:
        parser.error("Shuffling requires a mixed-bit calibration")
    shuffle = (
        torch.Generator(device="cuda").manual_seed(args.shuffle_seed)
        if args.shuffle_seed is not None
        else None
    )
    if args.fixed_depth and (
        args.allowance
        or not args.no_tail
        or args.strategy not in ("adaptive", "response")
    ):
        parser.error(
            "Fixed depth requires a no-tail group strategy and no error budget"
        )
    if args.scan_inputs and (args.model != "m04" or args.strategy != "response"):
        parser.error("Scan input statistics require M04 response calibration")
    if args.allowance and (
        not 0 < args.allowance <= 0.2
        or not args.no_tail
        or args.strategy not in ("adaptive", "response")
    ):
        parser.error("Set --no-tail with an adaptive or response budget in (0, .2]")
    if not 0 < args.row_tolerance < 1:
        parser.error("Expected 0 < row tolerance < 1")
    if (args.model == "m04") != bool(args.rom):
        parser.error("Supply --rom only for M04")
    if args.correct_bias and args.strategy != "response":
        parser.error("Bias correction requires response calibration")
    if args.fold and args.model != "s16":
        parser.error("Only S16 has foldable BN pairs")
    if args.out.exists():
        parser.error("Choose a new output directory")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Nothing exported.")
    print(torch.cuda.get_device_name(), flush=True)
    from archive import setup_env

    setup_env(args.model)
    net, digest, expected = release(args.model)
    if args.model == "m04":
        materialize_m04(net)
    folded = fold_norms(net) if args.fold and args.model == "s16" else 0
    deployed = sum(t.numel() for t in net.parameters())
    arrays, entries, stats = {}, [], {}
    rom_ids = set()
    if args.model == "m04":
        sys.path.insert(0, str(HERE / "mambapose"))
        tables, arrays["e1_packed"] = fixed_rom(net, args.rom)
        rom_ids = {id(t) for t in tables}
    processed = set()
    parameters = 0
    inventory = list(collect(net, args.model))
    check_nested(net, args.model)
    weights, means, offsets, calibration = {}, {}, {}, None
    if args.strategy == "response":
        from calibrate import channels, measure

        samples, calibration = measure(
            net, args.model, args.samples, scan_inputs=args.scan_inputs
        )
        weights, means = channels(net, samples)
        del samples
    for kind, name, tensor in inventory:
        if id(tensor) in rom_ids:
            processed.add(id(tensor))
            continue
        if kind == "parameter":
            parameters += tensor.numel()
        key = f"t{len(entries):05d}"
        if name.endswith(".stride") and args.model == "s16":
            # Distances and anchor centers use the stride in *pixels*. A scale
            # error is amplified by the grid coordinate in every output box.
            if tensor.tolist() != [8, 16, 32]:
                raise ValueError(f"Unexpected geometry at {name}")
            data, record = encode(tensor.to(torch.int8), 0.0)
        elif name.endswith(".reader.origin") and args.model == "m04":
            cell = tensor / 32
            if not torch.equal(cell, cell.char().float()):
                raise ValueError("Nonintegral cell origin")
            data = {
                "fixed": cell.char().cpu().numpy(),
                "shift": np.array([-5], np.int8),
            }
            record = {"int16": 0}
        elif (
            name in ("model._softplus_nodes", "model._gelu_residual_nodes")
            or ".data_preprocessor." in name
        ):
            frac = 8 if ".data_preprocessor." in name else 15
            z = torch.round(tensor * (1 << frac))
            if not torch.equal(z, z.short().float()):
                raise ValueError(name)
            data = {
                "fixed": z.short().cpu().numpy(),
                "shift": np.array([frac], np.int8),
            }
            record = {"int16": tensor.numel()}
        elif (
            args.strategy in ("adaptive", "response")
            and tensor.numel()
            and tensor.is_floating_point()
        ):
            from weight_grid import encode_adaptive, numerators

            fitted = tensor + offsets.pop(name) if name in offsets else tensor
            data, record = encode_adaptive(
                fitted,
                name,
                args.model,
                weights.get(name),
                not args.no_tail,
                args.allowance,
                args.fixed_depth,
                shuffle,
            )
            if args.correct_bias and name in means:
                num, frac = numerators(data)
                fitted = torch.from_numpy(num).to(tensor).reshape_as(tensor) * (
                    2.0**-frac
                )
                change = ((tensor - fitted) * means[name]).flatten(1).sum(1)
                offsets[name.removesuffix("weight") + "bias"] = change
                record["bias_correction_max"] = change.abs().max().item()
        else:
            data, record = encode(
                tensor,
                float("inf") if args.strategy == "uniform" else args.row_tolerance,
            )
        if "q8" in data and data["q8"].size + data["q16"].size != tensor.numel():
            raise ValueError(f"Incomplete group coverage at {name}")
        arrays.update({f"{key}_{suffix}": v for suffix, v in data.items()})
        entries.append(
            {"key": key, "kind": kind, "name": name, "shape": list(tensor.shape)}
        )
        stats[key] = record
        if len(entries) % 100 == 0:
            print(f"{len(entries)} tensors encoded", flush=True)
    if offsets:
        raise ValueError(f"Unapplied bias corrections {list(offsets)}")
    if parameters != deployed or processed != rom_ids:
        raise ValueError(f"Incomplete coverage: {parameters}/{deployed} parameters")
    index = {
        "format": 2,
        "model": args.model,
        "release_or_addon_sha256": digest,
        "packed_transition": bool(rom_ids),
        "entries": entries,
        "folded_bn": folded,
        "strategy": args.strategy,
        "allow_tail": not args.no_tail,
        "correct_bias": args.correct_bias,
    }
    summary = {
        "source_parameters": expected,
        "parameter_count": parameters,
        "tensors": len(entries),
        "integer_data_bytes": sum(v.nbytes for v in arrays.values()),
        "int16_outside_rom": sum(x["int16"] for x in stats.values()),
        "row_tolerance": args.row_tolerance if args.strategy == "row" else None,
        "relative_group_budget": args.allowance,
        "scan_inputs": args.scan_inputs,
        "fixed_depth": args.fixed_depth,
        "shuffle_seed": args.shuffle_seed,
        "calibration": calibration,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / "export"
        staged.mkdir()
        path = staged / "parameters.npz"
        np.savez(path, **arrays)
        verify_archive(path, arrays)
        (staged / "index.json").write_text(json.dumps(index, indent=2, allow_nan=False))
        (staged / "calibration-report.json").write_text(
            json.dumps({"summary": summary, "stats": stats}, indent=2, allow_nan=False)
        )
        if args.out.exists():
            raise FileExistsError(args.out)
        staged.rename(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
