"""Batched development counterpart of the standalone B1 Joint4 reader."""

import torch

from integer_ops import rshift, signed_div
from m04_integer import RD, P, U, interp, sqrt_floor

from .joint4 import select


def read(self, joints, memory):
    v = self.affine("model.project_cell", memory)
    local = self.affine("model.student.local", joints).clamp_min(0)
    q = self.affine("model.project_query", joints) + self.affine(
        "model.student.delta", local
    )

    def project(key, x):
        key = RD + key + "."
        return self.affine(key + "2", self.act(key + "1", self.affine(key + "0", x)))

    def softplus(key, z):
        return z.clamp_min(0) + interp(z, self.lut[key + "_softplus"], 4096)

    def tanh(key, z):
        return rshift(interp(z, self.lut[key + "_tanh"], 4096), 15 - P)

    chosen, selected, peak, total = select(q, v, project, softplus, rshift, P)
    a = project("direct", chosen)
    mu = tanh("mu", a[..., :2])
    variance = softplus("variance", a[..., 2:4])
    rho = tanh("cross", a[..., 4:5])
    cross = rshift(
        rho * sqrt_floor(variance.long().prod(-1, keepdim=True).clamp_min(1)), P
    )
    delta = 4 * tanh("offset", self.affine(RD + "offset", chosen))
    xy = self.corner[selected] + 16 * (mu + U) + delta
    cap = torch.tensor([191 * U, 255 * U], device=xy.device, dtype=torch.int32)
    # Q7 pixel coordinates cover [0, 255] on signed INT16.
    xy = rshift(torch.minimum(xy.clamp_min(0), cap), P - 7).short()
    pi = signed_div(peak * U, total)
    query = torch.cat((q, variance, cross.int(), pi.int()), -1)
    raw = self.affine(RD + "confidence", query).squeeze(-1)
    score = interp(raw, self.lut["score_sigmoid"], 4096).clamp(0, 32767).short()
    return {"xy": xy, "selected": selected.char(), "score": score}
