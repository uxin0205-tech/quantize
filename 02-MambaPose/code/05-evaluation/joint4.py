"""Only the 48-way competition is tiled. Final regressions still see all joints."""

import torch


def select(q, v, project, softplus, rshift, frac):
    n = q.shape[0]
    if q.shape != (n, 17, 24) or v.shape != (n, 48, 24):
        raise ValueError("Expected M04 E-1 direct and 17 joints")
    vectors, sites, peaks, totals = [], [], [], []
    for first in range(0, 17, 4):
        block = q[:, first : first + 4]
        pairs = rshift(block.long()[:, :, None] * v[:, None], frac).int()
        mass = softplus("mass", project("selector", pairs).squeeze(-1)) + 2
        idx = mass.argmax(-1, keepdim=True)
        vectors.append(pairs.gather(2, idx[..., None].expand(-1, -1, 1, 24)).squeeze(2))
        sites.append(idx.squeeze(-1))
        peaks.append(mass.gather(-1, idx).long())
        totals.append(mass.sum(-1, keepdim=True))
        del mass, pairs
    return tuple(torch.cat(rows, 1) for rows in (vectors, sites, peaks, totals))
