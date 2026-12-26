"""Bounded range coding for smooth INT16 lookup tables, exact at every address."""

import numpy as np
import torch


class Anchored:
    def __init__(self, base, delta, shift):
        self.base, self.delta, self.shift = base, delta, shift

    def numel(self):
        return self.delta.numel()

    def __getitem__(self, index):
        # Widen before addition. The result is a verified original INT16 entry.
        return (self.base[index >> self.shift].int() + self.delta[index].int()).short()


def compact(table):
    if table.dtype != torch.int16:
        raise TypeError("Expected INT16 input")
    if table.ndim != 1:
        return table
    a = table.cpu().numpy().astype(np.int32)
    for shift in range((len(a) - 1).bit_length(), 1, -1):
        width = 1 << shift
        blocks = np.pad(a, (0, (-len(a)) % width), mode="edge").reshape(-1, width)
        lo, hi = blocks.min(1), blocks.max(1)
        if (hi - lo).max() > 255:
            continue
        centers = ((lo + hi + 1) >> 1).astype(np.int16)
        delta = (blocks - centers[:, None]).reshape(-1)[: len(a)]
        if delta.min() < -128 or delta.max() > 127:
            raise ArithmeticError("Residual overflow")
        base = torch.from_numpy(centers).to(table.device)
        residual = torch.from_numpy(delta.astype(np.int8)).to(table.device)
        result = Anchored(base, residual, shift)
        indices = torch.arange(len(a), device=table.device)
        if not torch.equal(result[indices], table):
            raise ArithmeticError("Non-equivalent compressed table")
        if residual.nbytes + base.nbytes < table.nbytes:
            return result
    return table
