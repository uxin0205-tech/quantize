"""Collect input statistics from the release training split only. No floating checkpoint is saved."""

import hashlib
import random

import numpy as np
import torch
from torch import nn


def inputs(net, tag, count, seed, ids):
    if tag == "s16":
        from metrics import batches
        from shared import training

        items = random.Random(seed).sample(training(), count)
        for group in batches(items, 8):
            pixels = torch.from_numpy(np.stack([r[0] for r in group])).cuda()
            ids.extend(rec[2]["image"] for rec in group)
            yield pixels.float() / 255
    else:
        from research.data import partition_id, train_loader

        loader = train_loader("fit", seed=seed, workers=2, batch_size=32)
        for batch in loader:
            data = net.model.base.data_preprocessor(batch, False)
            take = min(count - len(ids), len(data["inputs"]))
            samples = data["data_samples"][:take]
            if any(partition_id(s.img_id) >= 980 for s in samples):
                raise ValueError("M04 calibration leaked into another partition")
            ids.extend(str(s.id) for s in samples)
            yield data["inputs"][:take]
            if len(ids) == count:
                break
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError("Unexpected calibration split")


def axis(layer, x):
    if isinstance(layer, nn.Conv2d) or (
        x.ndim == 4 and type(layer).__name__ == "Linear2d"
    ):
        return 1
    return x.ndim - 1


def sampled(layer, x, rows=768):
    c = axis(layer, x)
    if c == 1 and x.ndim == 4:
        b, _, h, w = x.shape
        n = b * h * w
        p = torch.arange(0, n, max(1, (n + rows - 1) // rows), device=x.device)
        return x[p // (h * w), :, p // w % h, p % w]
    m = x.reshape(-1, x.shape[-1])
    return m[:: max(1, (len(m) + rows - 1) // rows)]


@torch.no_grad()
def measure(net, tag, count, seed=1219, scan_inputs=False, observe_input=None):
    values, hooks, ids = {}, [], []

    def trace(name):
        def pre(layer, args):
            if observe_input is not None:
                observe_input(name + ".weight", layer, args[0])
            x = sampled(layer, args[0])
            if x.ndim != 2 or x.shape[1] != layer.weight.shape[1] * getattr(
                layer, "groups", 1
            ):
                raise ValueError(
                    f"Layout mismatch {name} {type(layer)} {args[0].shape}"
                )
            values.setdefault(name, []).append(x.contiguous())

        return pre

    for name, layer in net.named_modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            hooks.append(layer.register_forward_pre_hook(trace(name)))
    cores = []
    if scan_inputs and tag == "m04":
        from backbone_dse.models.exploration import es_pack
        from scan_study.portable import blocks

        for path, op in blocks(net.model).items():
            original = op.forward_core
            cores.append((op, original))

            def observe(x, original=original, op=op, path=path):
                idx = "model.model.base.backbone." + path
                packed = es_pack(x) if op._deploy_es2d else op._deploy_pack.apply(x)
                # Preserve direction and channel. Accumulate only second moments.
                rank = op.dt_projs_weight.shape[-1]
                dt = torch.einsum("bgcl,grc->bgrl", packed, op.x_proj_weight[:, :rank])
                for suffix, tokens in (
                    ("x_proj_weight", packed),
                    ("dt_projs_weight", dt),
                ):
                    if observe_input is not None:
                        observe_input(idx + "." + suffix, None, tokens)
                    moment = tokens.square().sum((0, 3))
                    values.setdefault(idx + "." + suffix, []).append(
                        moment.unsqueeze(0)
                    )
                return original(x)

            op.forward_core = observe
    try:
        for x in inputs(net, tag, count, seed, ids):
            if tag == "s16":
                y = net(x, task="detect")["detect"]
                net.pose_head(list(y[1]["one2one"]["feats"]))
            else:
                net(x)
    finally:
        for h in hooks:
            h.remove()
        for op, original in cores:
            op.forward_core = original
    if not values:
        raise ValueError("No activation samples")
    summary = {
        "count": len(ids),
        "seed": seed,
        "modules": len(values),
        "partition": "search-train" if tag == "s16" else "fit",
        "ids_digest": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    print("Training inputs", summary, flush=True)
    return {k: torch.cat(v) for k, v in values.items()}, summary


def channels(net, samples):
    """Diagonal response metric with a noise floor, expanded over spatial taps."""
    weights, means = {}, {}
    for name, x in samples.items():
        if name.endswith((".x_proj_weight", ".dt_projs_weight")):
            second = x.sum(0)
            weights[name] = (
                0.1 + 0.9 * second / second.mean(-1, keepdim=True).clamp_min(1e-15)
            )[:, None, :]
            continue
        layer = net.get_submodule(name)
        w = layer.weight
        mean = x.mean(0)
        second = x.square().mean(0)
        # A floor keeps infrequent channels in the objective even during quiet clips.
        energy = 0.9 * second / second.mean().clamp_min(1e-15) + 0.1
        groups = getattr(layer, "groups", 1)

        def expand(v, groups=groups, w=w):
            return (
                v.reshape(groups, -1)
                .repeat_interleave(w.shape[0] // groups, 0)
                .reshape(*w.shape[:2], *([1] * (w.ndim - 2)))
            )

        weights[name + ".weight"] = expand(energy)
        if layer.bias is not None:
            means[name + ".weight"] = expand(mean)
    return weights, means
