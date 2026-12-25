"""Distill Joint4 pixel outputs at the student's own integer argmax."""

import torch
import torch.nn.functional as F

from adaptive.m04_local import Reader, ste
from adaptive.m04_local import loss as vector_loss
from adaptive.m04_scan_fit import grid
from integer_ops import rshift
from m04_integer import RD, P, U, interp

from .competition import LAMBDA, terms
from .coordinate_plan import STRENGTH
from .site_readout import distances, gather
from .site_readout import weights as selection_weights


class PixelReader(Reader):
    """Reuse the frozen W8 affine/activation STE on the direct and offset paths."""

    def __init__(self, net):
        self.net = net
        self.change = {}
        self.step = {
            name: grid(net.layers[name])
            for name in (RD + "direct.0", RD + "direct.2", RD + "offset")
        }

    def tanh(self, name, raw, proxy):
        table = self.net.lut[name + "_tanh"]
        hard = rshift(interp(raw, table, 4096), 15 - P)
        # Input Q13, output Q15. Differentiate the active linear segment only.
        pos = raw + 4096 * 32
        i = (pos >> 5).clamp(0, table.numel() - 2)
        slope = (table[i + 1].float() - table[i].float()) / (32 * (1 << (15 - P)))
        slope *= (pos >= 0) & (pos < 32 * (table.numel() - 1))
        return hard, ste(hard, proxy * slope)

    def pixels(self, q, v, site):
        cell = v.gather(1, site[..., None].expand(-1, -1, v.shape[-1]))
        pairs = rshift((q.detach() * U).long() * (cell.detach() * U).int(), P).int()
        raw, proxy = self.affine(RD + "direct.0", pairs, q * cell)
        raw, proxy = self.activate(raw, proxy, RD + "direct.1", 2048)
        raw, proxy = self.affine(RD + "direct.2", raw, proxy)
        mu, mu_grad = self.tanh("mu", raw[..., :2], proxy[..., :2])
        delta, delta_grad = self.tanh(
            "offset", *self.affine(RD + "offset", pairs, q * cell)
        )
        xy = self.net.corner[site] + 16 * (mu + U) + 4 * delta
        cap = xy.new_tensor([191 * U, 255 * U])
        hard = rshift(torch.minimum(xy.clamp_min(0), cap), P - 7).short()
        smooth = (16 * mu_grad + 4 * delta_grad) * ((xy >= 0) & (xy <= cap))
        return hard.float() / 128 + (smooth - smooth.detach())


def residual(reader, output, table, idx):
    q, v, mass = output
    site = mass.detach().argmax(-1)
    target = gather(table[idx], site).float() / 128
    return reader.pixels(q, v, site) - target


def penalties(delta, scale, sigma, sensitivity, unit, agree):
    """Only the relative scale and OKS arms use annotated person area."""
    relative = delta * scale[:, None, :]

    def huber(x):
        return F.smooth_l1_loss(
            x, torch.zeros_like(x), beta=2.0, reduction="none"
        ).mean(-1)

    plain = huber(delta)
    e = (relative / (2 * sigma[:, None])).square().sum(-1) * 0.5
    return {
        "xy": plain,
        "joint": plain * sensitivity,
        "scale": huber(relative / unit),
        "oks": -torch.expm1(-e),
        "agree": plain * agree,
    }


def calibration(reader, parent, ref, table, fit, scale, sigma, ratio):
    """Match the initial gradient norm in q,v, using only training images."""
    delta = residual(reader, parent, table, fit)
    distance = delta.norm(dim=-1).mean(0)
    sensitivity = (distance / distance.mean()).clamp(0.5, 2.0)
    sensitivity /= sensitivity.mean()
    unit = scale[fit].median()
    energy = {}
    levels = {}
    # Recompute local readout derivatives in small batches. No backbone graph is held.
    for pos in torch.arange(len(fit), device=fit.device).split(32):
        idx = fit[pos]
        q, v, mass = (x[pos].detach() for x in parent)
        q.requires_grad_()
        v.requires_grad_()
        output = q, v, mass
        base, _ = vector_loss(output, ref, idx, 0, False)
        diff = residual(reader, output, table, idx)
        agree = mass.argmax(-1) == ref[2][idx].argmax(-1)
        errors = penalties(diff, scale[idx], sigma, sensitivity, unit, agree)
        for name, value in {"vector": base, **errors}.items():
            total = value.mean() * len(idx)
            grads = torch.autograd.grad(total, (q, v), retain_graph=True)
            energy[name] = energy.get(name, 0) + sum(
                x.double().square().sum() for x in grads
            )
            levels[name] = levels.get(name, 0) + total.detach()
    norms = {k: float(v.sqrt()) for k, v in energy.items()}
    if not all(0 < n < 1e8 for n in norms.values()):
        raise ArithmeticError(("Disconnected or invalid gradient", norms))
    coefficients = {k: ratio * norms["vector"] / norms[k] for k in errors}
    coefficients.update(
        {k: r / ratio * coefficients["xy"] for k, r in STRENGTH.items()}
    )
    coefficients["dual"] = coefficients["xy"]
    return {
        "mean_px_per_joint": distance.tolist(),
        "joint_weight": sensitivity.tolist(),
        "unit": float(unit),
        "initial": {k: float(x / len(fit)) for k, x in levels.items()},
        "norm": norms,
        "lambda": coefficients,
    }


def objective(reader, arm, table, scale, sigma, config, teacher_prob):
    coefficient = config["lambda"][arm]
    weights = scale.new_tensor(config["joint_weight"])
    cost = distances(table, teacher_prob.argmax(-1)) if arm == "dual" else None
    mode = "xy" if arm in (*STRENGTH, "dual") else arm

    def loss(output, ref, idx, distill, weight):
        if distill or weight:
            raise ValueError("Unexpected extra training objective")
        base, rate = vector_loss(output, ref, idx, distill, weight)
        # Match epoch selection to the prior vector and decoded controls.
        if not torch.is_grad_enabled():
            return base, rate
        diff = residual(reader, output, table, idx)
        mass, teacher = output[2], ref[2][idx]
        agree = mass.detach().argmax(-1) == teacher.argmax(-1)
        penalty = penalties(diff, scale[idx], sigma, weights, config["unit"], agree)[
            mode
        ]
        if arm == "dual":
            score = ref[3][idx]
            deficit, _ = terms(mass, teacher, score)
            amount = selection_weights(mass, teacher, score, cost[idx])
            base = base + LAMBDA * (deficit * amount).mean()
        return base + coefficient * penalty.mean(), rate

    return loss
