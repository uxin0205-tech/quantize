"""Correlated rounding at fixed precision and cost. Only calibration sees FP values."""

import argparse
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from archive import setup_env
from bitstorage import decode_groups, pack
from calibrate import channels, measure, sampled
from pack_model import fold_norms, materialize_m04, release
from region_fit import original
from region_layout import CORRELATED, REGIONS, Factory, check_field, home, region, write
from weight_grid import encode_adaptive, span


class Inputs:
    def __init__(self, tag, named):
        self.tag = tag
        self.named = named
        self.data = {}

    def __call__(self, name, layer, x):
        w = self.named[name]
        width = span(w, name, self.tag)
        if layer is None:
            # Input to one projection per direction, B x directions x C x length.
            values = x.permute(1, 0, 3, 2).flatten(1, 2)
            values = values[:, :: max(1, math.ceil(values.shape[1] / 1024))]
        elif isinstance(layer, nn.Conv2d):
            k, l = layer.kernel_size
            sy, sx = layer.stride
            py, px = layer.padding
            if layer.dilation != (1, 1) or layer.padding_mode != "zeros":
                raise ValueError(name)
            if py or px:
                x = torch.nn.functional.pad(x, (px, px, py, py))
            win = x.unfold(2, k, sy).unfold(3, l, sx)
            b, c, h, v = win.shape[:4]
            steps = min(384, b * h * v)
            # Sample positions from across batches, preserving the exact OIHW order.
            pos = (
                (torch.arange(steps, device=x.device) * 2 + 1)
                * (b * h * v)
                // (2 * steps)
            )
            z = win[pos // (h * v), :, pos // v % h, pos % v]
            values = z.reshape(steps, layer.groups, -1).transpose(0, 1)
        else:
            values = sampled(layer, x, 512)[None]
        g, n, c = values.shape
        expected = w.shape[-1] if w.ndim == 3 else w[0].numel()
        if c != expected or c % width or w.numel() % (g * c):
            raise ValueError((name, g, n, c, expected))
        blocks = (
            values.reshape(g, n, c // width, width)
            .transpose(1, 2)
            .reshape(-1, n, width)
            .float()
        )
        gram = blocks.transpose(1, 2) @ blocks
        sums = blocks.sum(1)
        if name not in self.data:
            self.data[name] = [gram, sums, n, g]
        else:
            item = self.data[name]
            item[0] += gram
            item[1] += sums
            item[2] += n

    def get(self, name, center):
        gram, sums, n, groups = self.data[name]
        H = gram / n
        if center:
            means = sums / n
            H = H - means[:, :, None] * means[:, None, :]
        H = (H + H.transpose(1, 2)) * 0.5
        var = H.diagonal(dim1=-2, dim2=-1)
        ridge = var.mean(-1, keepdim=True).clamp_min(1e-10) * 0.1
        var.add_(ridge)
        if not (var > 0).all():
            raise ValueError("Invalid covariance")
        return H, groups


def improve(weight, q, steps, h, groups, bits, iters=16):
    """Greedy integer coordinate descent with exact incremental quadratic gain."""
    d = h.size(-1)
    group_count = h.size(0) // groups
    rows = weight.numel() // (groups * group_count * d)

    def arrange(x):
        return (
            x.reshape(groups, rows, group_count, -1)
            .transpose(1, 2)
            .reshape(-1, rows, x.shape[-1])
        )

    scale = arrange(steps.reshape(-1, 1))
    old = arrange(q.float())
    w = arrange(weight.reshape(-1, d))
    delta = old - w / scale
    codes = old.clone()
    grad = delta @ h
    diag = h.diagonal(dim1=1, dim2=2)[:, None, :]
    start = (grad * delta).sum(-1, keepdim=True)
    top = (1 << (bits - 1)) - 1
    for _ in range(iters):
        shift = (-grad / diag).round().clamp(-2, 2)
        shift = (codes + shift).clamp(-top - 1, top) - codes
        gains = -shift * (2 * grad + shift * diag)
        gain, index = gains.max(2, keepdim=True)
        update = shift.gather(2, index) * (gain > 0)
        codes.scatter_add_(2, index, update)
        grad += update * h.gather(1, index.expand(-1, -1, d))
    diff = codes - w / scale
    end = ((diff @ h) * diff).sum(-1, keepdim=True)
    accept = (end < start) & (end >= 0)
    best = torch.where(accept, codes, old)
    final = torch.where(accept, end, start)
    data = {
        "initial": float((start * scale.square()).sum()),
        "final": float((final * scale.square()).sum()),
        "changed": int((old != best).sum()),
    }
    restored = (
        best.view(groups, group_count, rows, d).transpose(1, 2).reshape(-1, d).char()
    )
    return restored, data


def decode(bank, key, w):
    fields = {k[len(key) + 1 :]: v for k, v in bank.items() if k.startswith(key + "_")}
    q = decode_groups(fields, w.numel())["grid"]
    mult = torch.from_numpy(fields["mult"]).to(w.device).float().view(-1, 1)
    step = torch.where(mult < 0, -mult / 16, mult) * (
        2.0 ** -int(fields["shift"].item())
    )
    return torch.from_numpy(q).to(w.device), step, fields


def check_ternary(fmt, banks, key, w):
    t = w.flatten(0, 1) if w.ndim == 3 else w.flatten(1)
    checks = {}
    for method, spec in (
        ("exact", fmt.ExactTernaryWeightSpec()),
        ("paper", fmt.PaperTWNWeightSpec()),
        ("filter", fmt.FilterwiseTWNWeightSpec(0.75)),
    ):
        reference = fmt._quantize_weight(t, spec)
        q, step, _ = decode(banks[method], key, w)
        mismatch = int((reference.codes.reshape_as(w) != q.reshape_as(w)).sum())
        extra = {}
        if method == "exact":
            # Independent optimum for a ternary tensor. For k nonzeros the best
            # subset is the top k magnitudes and the multiplier is their mean.
            # The source GPU prefix sum uses FP32, which can change a near tie.
            a = w.reshape(-1).double()
            b = q.reshape(-1).double()
            mags = a.abs().sort(descending=True).values
            k = torch.arange(1, a.numel() + 1, device=w.device, dtype=torch.float64)
            best = (mags.cumsum(0).square() / k).max()
            active = b != 0
            count = active.sum().clamp_min(1)
            score = (a @ b).square() / count
            gap = float((best - score) / a.square().sum().clamp_min(1e-30))
            if not -1e-9 <= gap <= 1e-5 or (a[active].sign() != b[active]).any():
                raise ValueError((method, key, "bad ternary optimum", gap))
            if (
                active.any()
                and (~active).any()
                and a[active].abs().min() < a[~active].abs().max()
            ):
                raise ValueError((method, key, "invalid support"))
            extra["relative_optimum_gap"] = gap
            if mismatch:
                repeat = fmt._quantize_weight(t, spec)
                extra["repeat_mismatch"] = int((repeat.codes != reference.codes).sum())
                print(key, "Exact replay differences", mismatch, extra, flush=True)
        elif mismatch:
            raise ValueError((method, key, "ternary mismatch", mismatch))
        ref = reference.dequantized
        diff = (q * step).view_as(ref) - ref
        checks[method] = {
            **extra,
            "mismatch": mismatch,
            "error": float(diff.square().sum()),
            "energy": float(ref.square().sum()),
            "nonzero": int(torch.count_nonzero(q)),
        }
    return checks


def training_inputs(tag, store):
    torch.manual_seed(1219)
    fmt, _, _ = original()
    model, digest, _ = release(tag)
    if digest != store.meta["source_sha256"]:
        raise ValueError("Source changed")
    if tag == "s16":
        fold_norms(model)
    else:
        materialize_m04(model)
    named = dict(model.named_parameters())
    observer = Inputs(tag, named)
    handles = []
    if tag == "m04":
        # Some projections call F.linear or bmm on to_qkv.weight directly.
        # Sample those inputs after the corresponding attention LayerNorm.
        for i in (0, 2, 3):
            parent = f"model.model.base.head.tokenpose.transformer.layers.{i}.0.fn"
            linear = model.get_submodule(parent + ".fn.to_qkv")

            def capture(_module, _args, y, i=i, parent=parent, linear=linear):
                if i != 0 or y.shape[1] == 48:
                    observer(parent + ".fn.to_qkv.weight", linear, y)

            handles.append(
                model.get_submodule(parent + ".norm").register_forward_hook(capture)
            )
    try:
        samples, summary = measure(
            model, tag, 128, 1219, tag == "m04", observe_input=observer
        )
    finally:
        for handle in handles:
            handle.remove()
    if summary != store.meta["calibration"]:
        raise ValueError("Changed inputs")
    _, means = channels(model, samples)
    del samples
    return fmt, named, observer, means, summary


def project(tag, name, named, means, entries, source, target, h, g, bits):
    key = entries[name]["key"]
    w = named[name].detach().float().contiguous()
    q, step, fields = decode(source, key, w)
    new_q, info = improve(w, q, step, h, g, bits)
    codes = new_q.cpu().numpy()
    stream = pack(codes, bits)
    if stream.size != fields["stream"].size:
        raise ValueError(name)
    check_field({**fields, "stream": stream}, w.shape, codes)
    target[key + "_stream"] = stream
    if name in means:
        bias = name[:-6] + "bias"
        diff = w - (new_q * step).view_as(w)
        b = named[bias] + (diff * means[name]).flatten(1).sum(1)
        arrays, _ = encode_adaptive(b, bias, tag, permit_tail=False)
        for suffix, array in arrays.items():
            if suffix != "tail":
                target[entries[bias]["key"] + "_" + suffix] = array
    return info


@torch.no_grad()
def main(tag):
    dest = home(tag) / "correlated"
    if dest.exists():
        raise FileExistsError(dest)
    setup_env(tag)
    store = Factory(tag)
    fmt, named, observer, means, summary = training_inputs(tag, store)
    for k in ("w4", "w5", "w6", "exact", "paper", "filter"):
        store.arrays(dict.fromkeys(REGIONS[tag], k))
    results = {k: dict(store.values["w" + k[-1]]) for k in CORRELATED}
    entries = {e["name"]: e for e in store.header["entries"]}
    rows = []
    for name, entry in entries.items():
        zone = region(tag, entry)
        if not zone:
            continue
        key = entry["key"]
        w = named[name].detach().float().contiguous()
        info = {
            "name": name,
            "region": zone,
            "count": w.numel(),
            "ternary": check_ternary(fmt, store.values, key, w),
        }
        if name in observer.data:
            h, g = observer.get(name, name in means)
            for k in CORRELATED:
                info[k] = project(
                    tag,
                    name,
                    named,
                    means,
                    entries,
                    store.values["w" + k[-1]],
                    results[k],
                    h,
                    g,
                    int(k[-1]),
                )
        rows.append(info)
        if len(rows) % 25 == 0:
            print(len(rows), name, flush=True)
    meta = {
        "calibration": summary,
        "base_sha256": store.meta["base_sha256"],
        "steps": 16,
        "ridge": 0.1,
        "sha256": {},
        "unchanged": [r["name"] for r in rows if "c4" not in r],
    }
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "out"
        path.mkdir()
        for k, values in results.items():
            original_set = store.values["w" + k[-1]]
            if values.keys() != original_set.keys() or any(
                v.dtype != original_set[f].dtype or v.shape != original_set[f].shape
                for f, v in values.items()
            ):
                raise ValueError(k)
            f = path / (k + ".npz")
            np.savez(f, **values)
            meta["sha256"][k] = hashlib.sha256(f.read_bytes()).hexdigest()
        write(path / "bank.json", meta)
        write(path / "calibration.json", rows)
        path.rename(dest)
    print("Verified", len(rows), "three-way ternary comparisons", meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=tuple(REGIONS))
    main(parser.parse_args().tag)
