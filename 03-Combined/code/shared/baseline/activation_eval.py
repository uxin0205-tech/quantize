"""Offline accuracy probe for input quantization of Conv2d and Linear modules.

No changes to the source model or its class. Functional projections and non-linear
operators outside these modules are intentionally outside this ablation.
"""

from collections import Counter

from torch import nn

from calibrate import axis


def group_width(channels, size):
    return max(d for d in range(1, min(channels, size) + 1) if channels % d == 0)


def qdq(x, mode, a, width):
    x = x.movedim(a, -1)
    y = x.unflatten(-1, (-1, width))
    dims = (1, 2, 4) if y.ndim == 5 and mode == "image" else (-1,)
    # The common activation unit is 2^-11. Scales are integer counts of that unit.
    # Round ties to even. In the assessment graph only, undo the scale for the oracle.
    src = (y * 2048).round()
    step = (src.abs().amax(dims, keepdim=True) / 127).ceil().clamp(1, 32767)
    values = (src / step).round().clamp(-127, 127)
    return (values * step / 2048).flatten(-2).movedim(-1, a).contiguous()


def attach(net, mode, tag):
    counts = Counter()

    def wrapper(name, layer, old):
        def run(x, *args, **kwargs):
            a = axis(layer, x)
            n = x.shape[a]
            w = group_width(n, 16 if tag == "m04" else 8)
            counts[name] += 1
            return old(qdq(x, mode, a, w), *args, **kwargs)

        return run

    for name, layer in net.named_modules():
        if tag == "s16" and name == "graph.model.0.conv":
            continue  # byte-valued image is already exactly represented
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            layer.forward = wrapper(name, layer, layer.forward)
    return counts
