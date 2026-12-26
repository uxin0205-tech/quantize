"""Training-only supervision from a frozen integer teacher on an 8 by 6 pose grid."""

import torch

PLANS = {"vector": "fza", "plain": "fzb", "spatial": "fzc", "rolled": "fzd"}
LAMBDA = 0.20


def terms(mass, teacher, score):
    """A differentiable shortfall at the student's strongest non-teacher site."""
    if (
        mass.shape != teacher.shape
        or mass.shape[-2:] != (17, 48)
        or score.shape != mass.shape[:-1]
    ):
        raise ValueError("Wrong grid")
    # Integer Softplus adds 2 even when the logit is far below zero.
    site = teacher.argmax(-1, keepdim=True)
    rival = mass.detach().scatter(-1, site, -1).argmax(-1, keepdim=True)

    def margin(values):
        a = values.gather(-1, site)
        b = values.gather(-1, rival)
        return ((a - b) / (a + b).clamp_min(1e-12)).squeeze(-1)

    shortfall = (margin(teacher) - margin(mass)).relu().square()
    x = (site % 6 - rival % 6).float()
    y = (site // 6 - rival // 6).float()
    distance = ((x.square() + y.square()) / 74).sqrt().squeeze(-1)
    influence = 0.25 + score.detach() * (0.5 + 2.5 * distance)
    return shortfall, (influence / influence.mean()).detach()


def objective(mode):
    if mode not in PLANS:
        raise ValueError(mode)
    from adaptive.m04_local import loss as baseline

    def loss(output, ref, index, distill, weight):
        if weight or distill:
            raise ValueError("Use the same vector objective throughout")
        base, rate = baseline(output, ref, index, distill, weight)
        # All four tracks select epochs with the exact same unmodified validation objective.
        if mode == "vector" or not torch.is_grad_enabled():
            return base, rate
        deficit, emphasis = terms(output[2], ref[2][index], ref[3][index])
        if mode == "spatial":
            deficit = deficit * emphasis
        if mode == "rolled":
            deficit = deficit * emphasis.roll(1, 1)
        return base + LAMBDA * deficit.mean(), rate

    return loss
