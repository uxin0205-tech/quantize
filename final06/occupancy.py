"""Spatial and confidence weighting used exclusively while fitting integer S16 matrices."""

import torch

from integer_ops import ONE

from .b1 import BALL, BAT

OPTIONS = {"uniform": "fzu", "boundary": "fzb", "occupancy": "fzo", "rolled": "fzr"}


def distribution(x):
    return (x + 1e-6) / (x.mean((1, 2), keepdim=True) + 1e-6)


def location(boxes, h, w, stride, points, device):
    """Give sub-stride objects mass even if their centre is between grid sites."""
    maps = torch.zeros((len(boxes), h, w), device=device)
    flat = [
        (i, x, y, a, b, k)
        for i, objects in enumerate(boxes)
        for x, y, a, b, k in objects
        if a > 0 and b > 0 and ((k == 2) if points else (k in (0, 1)))
    ]
    if not flat:
        return maps
    img, x, y, a, b, _kind = torch.tensor(flat, dtype=torch.float32, device=device).T
    sx = (a / stride / 2).clamp(0.5, 2.0)
    sy = (b / stride / 2).clamp(0.5, 2.0)
    xx = (torch.arange(w, device=device) + 0.5 - x[:, None] / stride) / sx[:, None]
    yy = (torch.arange(h, device=device) + 0.5 - y[:, None] / stride) / sy[:, None]
    kernels = (-0.5 * (xx[:, None, :].square() + yy[:, :, None].square())).exp()
    kernels = kernels / kernels.sum((1, 2), keepdim=True).clamp_min(1e-6)
    # Equal treatment of large examples, at most 3x more weight for small targets.
    factor = (stride / torch.sqrt(a * b)).clamp(1, 3)
    # Use a fixed summation order instead of repeated CUDA scatter-add indices.
    for i in range(len(boxes)):
        maps[i] = (kernels * (factor * (img == i))[:, None, None]).sum(0)
    return maps


def weights(mode, reference, prediction, boxes, stride, points):
    if (
        mode not in OPTIONS
        or reference.shape != prediction.shape
        or reference.shape[-1] != 2
    ):
        raise ValueError("Unexpected BBAT calibration view")
    n, h, w, _ = reference.shape
    if mode == "uniform":
        return torch.ones((n, h, w), device=reference.device) / (h * w)
    a = (reference.float() / ONE).sigmoid()
    b = (prediction.float() / ONE).sigmoid()
    floor = torch.tensor([BALL, BAT], device=a.device) / 32768
    gap = torch.minimum((a - floor).abs(), (b - floor).abs())
    disagree = ((a >= floor) != (b >= floor)).float()
    signal = (-gap / 0.06).exp() + disagree
    target = signal[..., 1] if points else signal.amax(-1)
    importance = distribution(target)
    if mode != "boundary":
        occupied = location(boxes, h, w, stride, points, a.device)
        centered = distribution(occupied)
        importance = 0.5 * (importance + centered)
        if mode == "rolled":
            importance = importance.roll((h // 2, w // 2), (1, 2))
    return (0.25 + 0.75 * importance) / (h * w)


def gather(mode, teacher, student, items):
    from adaptive.data import batches_for
    from adaptive.restore import Moments, layers

    moments = Moments()
    audit = {}
    for domain, images in items.items():
        seen = 0
        for pixels, boxes, _ in batches_for(domain, images):
            truth = teacher(pixels, ("pose",))
            codes = student(pixels, ("pose",))
            seen += len(pixels)
            for task, name, cls, kind in layers():
                if task != "pose":
                    continue
                z = codes[name]
                n, h, w, c = z.shape
                stride = pixels.shape[-1] // w
                if (
                    stride not in (8, 16, 32)
                    or stride * h != pixels.shape[-2]
                    or stride * w != pixels.shape[-1]
                ):
                    raise ValueError("Geometry mismatch")
                mass = weights(
                    mode,
                    truth[cls],
                    student.scores[cls],
                    boxes if domain != "person" else [[] for _ in boxes],
                    stride,
                    kind == "kpt",
                )
                if not torch.allclose(
                    mass.sum((1, 2)), torch.ones(n, device=z.device), atol=1e-5
                ):
                    raise ArithmeticError("Per-image loss not balanced")
                x = z.reshape(-1, c).float() / ONE
                y = truth[name].reshape(-1, truth[name].size(-1)).float() / ONE
                moments.add(name, x, y, mass)
        audit[domain] = seen
        print(mode, domain, seen, flush=True)
    return moments, audit
