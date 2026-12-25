"""CPU cross-checks with the archived W8 tables and a host integer projection."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from integer_ops import Origin, fixed, rshift
from m04_integer import RD, P, U, interp

from .coordinate_loss import PixelReader, calibration, objective, penalties, vector_loss
from .coordinate_plan import ARMS, RATIO, SIGMAS
from .coordinate_queue import plan
from .protocol import BASE, original, read
from .site_readout import coordinates, gather


def recode(x, width):
    groups = x.unflatten(-1, (-1, width))
    step = ((groups.abs().amax(-1) + 126) // 127).clamp(1, 32767)
    code = (groups.double() / step[..., None]).round().clamp(-127, 127)
    return code.flatten(-2).char(), step.short()


class Layer:
    def __init__(self, source, name):
        data, shape = source.raw[name + ".weight"]
        self.n, self.c = shape
        self.g = next(g for g in (16, 8, 4, 2, 1) if self.c % g == 0)
        self.q = torch.from_numpy(data["grid"])
        self.mul = torch.from_numpy(data["mult"])
        raw, self.shift = fixed(data, shape)
        self.w = torch.from_numpy(raw).long()
        self.b = 0
        if name + ".bias" in source.raw:
            bias, frac = fixed(*source.raw[name + ".bias"])
            self.b = rshift(torch.from_numpy(bias).long(), frac - P - self.shift)

    def codes(self, a, s):
        x = a.long() * s.repeat_interleave(self.g, -1)
        return rshift(x @ self.w.T + self.b, self.shift).int()


def cpu_net():
    path = original("m04") / "packed" / BASE
    src = Origin(path, "m04")
    origin, frac = fixed(*src.raw[RD + "origin"])
    layers = {RD + k: Layer(src, RD + k) for k in ("direct.0", "direct.2", "offset")}
    with np.load(path / "tables.npz") as f:
        lut = {k: torch.from_numpy(f[v]) for k, v in read(path / "sites.json").items()}
    return SimpleNamespace(
        corner=rshift(torch.from_numpy(origin), frac - P),
        lut=lut,
        layers=layers,
        affine=lambda name, x: layers[name].codes(*recode(x, layers[name].g)),
        act=lambda name, x: x.clamp_min(0) + interp(x, lut[name], 2048),
    )


class CoordinateTests(TestCase):
    @patch("adaptive.m04_local.recode", recode)
    def test_ste_and_losses(self):
        torch.manual_seed(7)
        net = cpu_net()
        reader = PixelReader(net)
        q = torch.randint(-U, U, (4, 17, 24))
        v = torch.randint(-U, U, (4, 48, 24))
        ref_grid = coordinates(net, q, v)
        p = torch.rand(4, 17, 48) + 0.1
        prob = p / p.sum(-1, keepdim=True)
        ref = (q.float() / U, v.float() / U, prob, torch.ones(4, 17))
        q2 = (q + torch.randint(-500, 500, q.shape)).int()
        v2 = (v + torch.randint(-500, 500, v.shape)).int()
        mass = p.clone()
        mass[:, 1::2, 2] = 3
        site = mass.argmax(-1)
        a = (q2.float() / U).requires_grad_()
        b = (v2.float() / U).requires_grad_()
        xy = reader.pixels(a, b, site)
        self.assertTrue(torch.equal(xy * 128, gather(coordinates(net, q2, v2), site)))
        unused = torch.ones(4, 48, dtype=torch.bool).scatter_(1, site, False)
        g = torch.autograd.grad(xy.square().mean(), b)[0]
        self.assertTrue(g.abs().sum() > 0 and not g[unused].count_nonzero())
        fit = torch.tensor([0, 1, 2])
        parent = tuple(x.detach()[fit] for x in (a, b, mass))
        scale = torch.rand(4, 2) * 0.01 + 0.01
        sigma = torch.tensor(SIGMAS)
        cfg = calibration(reader, parent, ref, ref_grid, fit, scale, sigma, RATIO)
        self.assertEqual(set(cfg["lambda"]), set(ARMS))
        idx = torch.arange(4)
        out = a, b, mass.requires_grad_()
        base, _ = vector_loss(out, ref, idx, 0.0, False)
        norms = {}
        for arm in ARMS:
            fn = objective(reader, arm, ref_grid, scale, sigma, cfg, prob)
            with torch.no_grad():
                self.assertEqual(fn(out, ref, idx, 0, False)[0], base.detach())
            loss = fn(out, ref, idx, 0, False)[0]
            grad = torch.autograd.grad(loss - base, out, retain_graph=True)
            self.assertEqual(bool(grad[2].count_nonzero()), arm == "dual")
            norms[arm] = float(grad[0].norm())
            self.assertTrue(0 < norms[arm] < 1e5)
        self.assertAlmostEqual(norms["high"] / norms["low"], 5.0, places=4)

    def test_geometry(self):
        d = torch.ones(2, 17, 2)
        d[:, :, 1] = 0
        sig = torch.tensor(SIGMAS)
        scale = torch.tensor([[0.01, 0.01], [0.02, 0.02]])
        terms = penalties(d, scale, sig, torch.ones(17), 0.01, torch.ones(2, 17))
        self.assertEqual(terms["xy"][0, 0], terms["xy"][1, 0])
        self.assertLess(terms["scale"][0, 0], terms["scale"][1, 0])
        self.assertGreater(terms["oks"][0, 1], terms["oks"][0, 9])
        self.assertAlmostEqual(float(terms["oks"][0, 1]), 1 - np.exp(-0.02))

    def test_dependencies(self):
        jobs = plan()
        self.assertEqual(jobs[0].name, "pilot")
        required = {}
        for job in jobs:
            deps = required[job.name] = set(job.after)
            for prev in job.after:
                deps.update(required[prev])
            if job.name != "pilot":
                self.assertIn("pilot", deps)
            if job.name.startswith("score-"):
                self.assertIn(job.name.replace("score-", "fit-"), deps)
        self.assertEqual(sum(j.name.startswith("fit-") for j in jobs), 24)


if __name__ == "__main__":
    main()
