"""Statically grouped integer weight grids with a sparse, in-band INT16 escape.

The sign of the per-group byte selects one of two fixed binary shifts.
This file fits scales offline. The decoder can return integer numerators only.
"""

import math

import numpy as np
import torch


def span(tensor, name, model):
    if tensor.ndim <= 1:
        count, target = tensor.numel(), 16
    elif tensor.ndim == 4:
        area = tensor.shape[-1] * tensor.shape[-2]
        count = tensor.shape[1] * area
        target = 8 * area if area > 1 else 64
    else:
        # SS2D directions, delta ranks and output dimensions stay independent.
        count = tensor.shape[-1]
        target = (
            32
            if model == "m04"
            and any(
                key in name
                for key in (
                    "proj_weight",
                    "projs_weight",
                    "in_proj",
                    "out_proj",
                    ".qkv",
                )
            )
            else 64
        )
    return max(k for k in range(1, min(count, target) + 1) if count % k == 0)


def optimal(z, peak, a, skip=None, top=127):
    """Search the integer multiplier, optionally excluding one outlier."""
    error = torch.full_like(peak, torch.inf)
    chosen = torch.ones_like(peak)
    for ratio in (1.0, 0.98, 0.94, 0.9, 0.84, 0.75, 0.6):
        target = (ratio / top) * peak
        fine = target <= (127.0 / 16)
        ideal = torch.where(fine, target * 16, target)
        for m in (ideal.floor(), ideal.ceil()):
            m = m.clamp(1, 127)
            step = torch.where(fine, m / 16.0, m)
            q = (z / step).round().clamp(-top, top)
            loss = (z - q * step).square() * a
            if skip is not None:
                # The outlier uses Q4 relative to the selected grid.
                t = z.gather(1, skip)
                q16 = (t * 16 / step).round().clamp(-32768, 32767)
                loss.scatter_(
                    1, skip, (t - q16 * step / 16).square() * a.gather(1, skip)
                )
            sse = loss.sum(1, keepdim=True)
            chosen = torch.where(sse < error, torch.where(fine, -m, m), chosen)
            error = torch.minimum(error, sse)
    return error, chosen


def encode_adaptive(
    tensor,
    name,
    model,
    importance=None,
    permit_tail=True,
    allowance=0,
    forced=0,
    shuffle=None,
):
    width = span(tensor, name, model)
    x = tensor.detach().to(device="cuda", dtype=torch.float32).reshape(-1, width)
    peak = x.abs().max().item()
    if not math.isfinite(peak):
        raise ValueError(name)
    shift = math.floor(math.log2(127 * 127 / peak)) if peak else 0
    if not -60 <= shift <= 60:
        raise ValueError(f"Unsupported grid for {name}")
    z = x * (2.0**shift)
    a = (
        torch.ones_like(z)
        if importance is None
        else importance.expand_as(tensor).reshape_as(z).contiguous()
    )
    best, flag = optimal(z, z.abs().amax(1, keepdim=True), a)
    energy = (a * z.square()).sum(1, keepdim=True)
    marked = torch.zeros_like(z, dtype=torch.bool)
    before = best
    bits = torch.full_like(best, 8, dtype=torch.int8)
    if (
        (allowance or forced)
        and tensor.numel() >= 8192
        and tensor.ndim >= 2
        and width >= 16
        and name.endswith(("weight", "projs_weight"))
    ):
        if permit_tail:
            raise ValueError(
                "Low-bit storage and the INT16 escape are mutually exclusive"
            )
        # Same absolute weighted error budget for every group feeding an output.
        # Low-energy inputs can tolerate a larger *relative* error. Critically,
        # this bound applies to the complete row even if every group is changed.
        row_size = tensor[0].numel() if tensor.ndim == 4 else tensor.shape[-1]
        per_row = row_size // width
        mean_energy = energy.view(-1, per_row).mean(1, keepdim=True)
        budget = mean_energy.expand(-1, per_row).reshape(-1, 1) * allowance**2
        candidates = {8: (best, flag)}
        for depth in (forced,) if forced else (7, 6, 4):
            factor = 1 << (8 - depth)
            low = z / factor
            loss, choice = optimal(
                low, low.abs().amax(1, keepdim=True), a, top=(1 << (depth - 1)) - 1
            )
            loss = loss * (factor * factor)
            candidates[depth] = (loss, choice)
            accept = (
                torch.ones_like(bits, dtype=torch.bool)
                if forced
                else loss <= before + budget
            )
            bits = torch.where(accept, depth, bits)
            best = torch.where(accept, loss, best)
            flag = torch.where(accept, choice, flag)
        if shuffle is not None:
            # Counterfactual control: same count per tensor and identical packed
            # byte cost. Only the assignment of widths to input groups changes.
            order = torch.randperm(len(bits), generator=shuffle, device=x.device)
            bits = bits[order]
            for depth, (error_at_depth, flag_at_depth) in candidates.items():
                best = torch.where(bits == depth, error_at_depth, best)
                flag = torch.where(bits == depth, flag_at_depth, flag)
    if permit_tail and width >= 8 and z.numel() >= 256:
        top, loc = torch.topk(z.abs(), 2, dim=1)
        skip = loc[:, :1]
        other, alt = optimal(z, top[:, 1:2], a, skip)
        # Spend at most one exception per 256 stored weights in each tensor.
        gain = (best - other) / energy.clamp_min(1e-30)
        possible = (best > 0.009**2 * energy) & (other <= 0.65 * best)
        score = torch.where(possible, gain, 0.0).flatten()
        n = min(len(z), z.numel() // 256)
        indices = score.topk(n).indices
        choose = torch.zeros_like(score, dtype=torch.bool)
        choose[indices] = score[indices] > 0
        choose = choose[:, None]
        flag = torch.where(choose, alt, flag)
        best = torch.where(choose, other, best)
        marked.scatter_(1, skip, choose)
    step = torch.where(flag < 0, flag / -16, flag)
    factor = (1 << (8 - bits.int())).float()
    peak_code = 128 / factor - 1
    q = (z / (step * factor)).round().clamp(-peak_code, peak_code) * factor
    tail = (z / step * 16)[marked].round().clamp(-32768, 32767)
    q.masked_fill_(marked, -128)
    data = {
        "grid": q.char().cpu().numpy(),
        "tail": tail.short().cpu().numpy(),
        "mult": flag.flatten().char().cpu().numpy(),
        "shift": np.array([shift], np.int8),
    }
    if allowance or forced:
        data["bits"] = bits.flatten().cpu().numpy()
    denom = max(energy.sum().item(), 1e-30)
    return data, {
        "int16": tail.numel(),
        "width": width,
        "groups": len(z),
        "weighted": importance is not None,
        "initial_relative_l2": math.sqrt(before.sum().item() / denom),
        "relative_l2": math.sqrt(best.sum().item() / denom),
    }


def numerators(data):
    """Return exact integer weights and common fractional shift, without a float scale."""
    q, m, tail = (data[k] for k in ("grid", "mult", "tail"))
    if (
        q.ndim != 2
        or m.shape != (len(q),)
        or np.any((m == 0) | (m == -128))
        or data["shift"].shape != (1,)
        or tail.ndim != 1
        or q.dtype != np.int8
        or tail.dtype != np.int16
        or m.dtype != np.int8
    ):
        raise ValueError("Malformed grid")
    marked = q == -128
    if int(marked.sum()) != tail.size:
        raise ValueError("Mismatch between escape codes and exception stream")
    # Worst-case numerator is 32768 * 127 * 16, within signed INT32.
    numerator = q.astype(np.int32) * 16
    numerator[marked] = tail
    multiplier = m.astype(np.int32)[:, None]
    numerator *= np.where(multiplier < 0, -multiplier, multiplier * 16)
    return numerator, int(data["shift"][0]) + 8
