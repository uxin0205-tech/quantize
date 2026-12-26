"""Fit original YOLO LSQ steps to M04 input statistics. Quantized grid replay at every step."""

import argparse
from collections import defaultdict

import torch

from archive import setup_env
from region_fit import int_scale, original

from .feedback import centered, refine
from .fit import correct_bias
from .grids import decode, encode, original_shape, transform
from .m04_data import TAG
from .m04_fit import Moments, block_diagonal, mixture, original_weights
from .storage import Bank


def learn(fmt, qat, w, start, H, groups, bits, steps):
    codes, scales, shift = start
    d = codes.size(-1)
    blocks = H.size(0) // groups
    x = w.reshape(-1, d)
    spec = fmt.UniformWeightSpec(bits)
    quant = qat.TrainableWeightFakeQuantizer(
        spec, initial_scales=scales.flatten().clamp_min(2e-8)
    ).to(w.device)
    quant.set_blend_ratio(1.0)
    optimizer = torch.optim.Adam([quant.scale_parameter], lr=0.025, eps=1e-12)

    def squared(delta):
        r = transform(delta, groups, blocks)
        loss = ((r @ H) * r).sum(-1, keepdim=True)
        return original_shape(loss, groups, blocks)

    norm = squared(x).clamp_min(1e-16)
    best = squared(x - codes * scales)
    initial = float(best.sum())
    q = codes.clone()
    step = scales.clone()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = (squared(quant(x) - x) / norm).sum()
            loss.backward()
        optimizer.step()
        _, s = int_scale(quant.scale.detach().reshape(-1, 1), shift)
        v = (x / s).round().clamp(spec.qmin, spec.qmax).char()
        error = squared(x - v * s)
        take = (error >= 0) & (error < best)
        q = torch.where(take, v, q)
        step = torch.where(take, s, step)
        best = torch.where(take, error, best)
    multi, fixed = int_scale(step, shift)
    if (
        not torch.equal(step, fixed)
        or not torch.isfinite(quant.scale).all()
        or not torch.isfinite(best).all()
    ):
        raise ValueError("LSQ replay")
    return (
        q,
        multi,
        step,
        shift,
        {
            "initial": initial,
            "final": float(best.sum()),
            "changed": int((codes != q).sum()),
            "changed_steps": int((step != scales).sum()),
        },
    )


@torch.no_grad()
def main(bitwidths):
    setup_env(TAG)
    bank = Bank(TAG)
    if (bank.root / "locked.json").exists():
        raise ValueError("Locked")
    torch.manual_seed(1220)
    stats = Moments(bank)
    named = original_weights(bank)
    fmt, qat, _ = original()
    for bits in bitwidths:
        values = defaultdict(dict)
        logs = defaultdict(dict)
        todo = [
            prefix for prefix in "elb" if not (bank.store / f"{prefix}{bits}").exists()
        ]
        if not todo:
            continue
        src = bank.data(f"w{bits}")
        for i, key in enumerate(bank.matrices):
            name = bank.entries[key]["name"]
            has_bias = name.endswith(".weight") and name[:-6] + "bias" in named
            w = named[name].detach().float().contiguous()
            start = decode(src[key], w)
            d = start[0].shape[-1]
            raw, mu = mixture(stats.gather(key), "flat")
            g = len(raw)
            H = centered(raw, mu, d, has_bias)
            tiles = block_diagonal(H, d)
            for mode in ("e", "l"):
                if mode not in todo and not (mode == "l" and "b" in todo):
                    continue
                gram = (
                    torch.diag_embed(tiles.diagonal(dim1=-2, dim2=-1))
                    if mode == "e"
                    else tiles
                )
                q, m, s, shift, record = learn(fmt, qat, w, start, gram, g, bits, 24)
                for version in "e" if mode == "e" else "lb":
                    if version not in todo:
                        continue
                    diag = {"fit": record}
                    if version == "b":
                        q, m, s, shift, extra = refine(w, q, s, shift, H, bits)
                        diag["feedback"] = extra
                    values[version][key] = encode(q, m, shift, w, bits)
                    if has_bias:
                        b, fields = correct_bias(
                            bank,
                            name,
                            named,
                            w - (q * s).view_as(w),
                            mu.reshape(-1, d),
                            g,
                            TAG,
                        )
                        values[version][b] = fields
                    logs[version][name] = diag
            if (i + 1) % 16 == 0:
                print("LSQ", bits, i + 1, len(bank.matrices), flush=True)
        for prefix in todo:
            recipe = {
                "source": "YOLO TrainableWeightFakeQuantizer",
                "steps": 24,
                "lr": 0.025,
                "second_order": "diagonal" if prefix == "e" else "group",
                "cross_groups": prefix == "b",
                "moments": "flat",
                "seed": stats.meta["seed"],
                "data": {label: v["sha256"] for label, v in stats.meta["data"].items()},
            }
            bank.save(f"{prefix}{bits}", bits, values[prefix], recipe, logs[prefix])
            print("Saved", prefix, bits, len(logs[prefix]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bits", type=int, choices=[3, 4, 5, 6], nargs="+")
    main(p.parse_args().bits)
