"""Unpack rank-banked signed Q15 E-1 ROM into signed centered table entries."""

import torch


def decode(data):
    # Offset arrays may be at odd byte boundaries. Assemble little endian words.
    tables = data[:8192].view(torch.int16)
    pos = 8192
    for rows, width in [(1536, 32), (1152, 16), (1152, 16), (2304, 16)]:
        start = data[pos : pos + rows].int()[:, None]
        pos += rows
        words = data[pos : pos + 2 * (rows + 1)].int().view(-1, 2) & 255
        offsets = words[:, 0] + words[:, 1] * 256
        size = int(offsets[-1].item())
        pos += 2 * (rows + 1)
        codes = data[pos : pos + size]
        pos += size
        length = offsets.diff()[:, None]
        i = torch.arange(width, device=data.device, dtype=torch.int32) - start
        rank = i.clamp_min(0)
        loc = (rank + offsets[:-1, None]).clamp_max(size - 1)
        bank = ((2 * rank + 1) * 16 // (2 * length.clamp_min(1))).clamp_max(15)
        value = tables[(256 * bank + (codes[loc.long()].int() & 255)).long()].int()
        yield torch.where(i < 0, 16384, torch.where(i >= length, -16384, value)).short()
    if pos != data.numel():
        raise ValueError("Unexpected E-1 length")
