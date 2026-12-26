"""Training and diagnostic access to the frozen M04 direct coordinates at all 48 sites."""

import math
from types import MethodType
from unittest.mock import patch

import torch

from integer_ops import rshift
from m04_integer import RD, P, U, interp

from . import pose_reader
from .competition import LAMBDA, objective, terms


def gather(grid, sites):
    if grid.shape != (*sites.shape, 48, 2):
        raise ValueError("Expected one 48-cell prediction per joint")
    return grid.gather(2, sites.long()[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)


@torch.no_grad()
def coordinates(net, q, v):
    """Q7 output in crop pixels. The extra axis consists of independent readout rows."""
    if q.shape[1:] != (17, 24) or v.shape != (len(q), 48, 24):
        raise ValueError("Unexpected joint or cell vectors")
    pairs = rshift(q.long()[:, :, None] * v[:, None], P).int()
    prefix = RD + "direct."
    hidden = net.act(prefix + "1", net.affine(prefix + "0", pairs))
    direct = net.affine(prefix + "2", hidden)

    def tanh(name, z):
        return rshift(interp(z, net.lut[name + "_tanh"], 4096), 15 - P)

    mu = tanh("mu", direct[..., :2])
    offset = 4 * tanh("offset", net.affine(RD + "offset", pairs))
    xy = net.corner.reshape(1, 1, 48, 2) + 16 * (mu + U) + offset
    cap = xy.new_tensor([191 * U, 255 * U])
    return rshift(torch.minimum(xy.clamp_min(0), cap), P - 7).short()


@torch.no_grad()
def inspect(net, images):
    vectors = []

    def capture(q, v, *args):
        vectors.append((q, v))
        return select(q, v, *args)

    select = pose_reader.select
    with (
        patch.object(net, "read", MethodType(pose_reader.read, net)),
        patch.object(pose_reader, "select", capture),
    ):
        out = net(images)
    (qv,) = vectors
    grid = coordinates(net, *qv)
    if not torch.equal(gather(grid, out["selected"]), out["xy"]):
        raise ValueError("Mismatch with deployed Joint4 coordinates")
    return out, grid


def distances(grid, sites):
    """Training-only W8 penalty, in the units of the prior normalized grid distance."""
    center = gather(grid, sites)
    return (
        (grid.int() - center[:, :, None].int()).float().norm(dim=-1)
        / (128 * 32 * math.sqrt(74))
    ).clamp_max(1)


def weights(mass, teacher, score, cost):
    site = teacher.argmax(-1, keepdim=True)
    rival = mass.detach().scatter(-1, site, -1).argmax(-1, keepdim=True)
    cost = cost.gather(-1, rival).squeeze(-1)
    scale = 0.25 + score.detach() * (0.5 + 2.5 * cost)
    return (scale / scale.mean()).detach()


def objective_for(mode, cost=None):
    if mode in ("vector", "plain", "spatial"):
        return objective(mode)
    if mode not in ("decoded", "permuted") or cost is None:
        raise ValueError(mode)
    from adaptive.m04_local import loss as baseline

    def loss(output, ref, index, distill, weight):
        if distill or weight:
            raise ValueError("Inconsistent QAT baseline")
        base, rate = baseline(output, ref, index, distill, weight)
        if not torch.is_grad_enabled():
            return base, rate
        mass = output[2]
        teacher, score = ref[2][index], ref[3][index]
        deficit, _ = terms(mass, teacher, score)
        amount = weights(mass, teacher, score, cost[index])
        if mode == "permuted":
            amount = amount.roll(1, 1)
        return base + LAMBDA * (deficit * amount).mean(), rate

    return loss
