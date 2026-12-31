"""Mixed-width straight-through training on the native M04 integer graph."""

import math

import design as d
import numpy as np
import torch
import torch.nn.functional as F
from adaptive.grids import encode
from adaptive.m04_block import Output, const
from adaptive.m04_local import loss as vector_loss
from adaptive.m04_local import ste
from adaptive.m04_trace import effective
from bitstorage import decode_groups
from integer_ops import fixed, recode, rshift, signed_div
from m04_integer import RD, P, U, interp, sqrt_floor
from region_fit import int_scale
from study27.pose_grid import Matrix, Model, Route, Transformer, bounds, tensors


class Projection(Matrix):
    """Preserve alphabet, signed step format, shift and bit count of each matrix."""

    def __init__(self, entry, zone, ops, initial, teacher, arm):
        self.zone, self.ops, self.bits = zone, ops, d.BITS[zone]
        self.name = entry["name"].removesuffix(".weight")
        self.cfg = {"fixed_code": arm == "f"}
        self.shape = tuple(entry["shape"])
        n = math.prod(self.shape)
        src = decode_groups(initial, n)
        self.shift = int(src["shift"].item())
        self.q0 = tensors(src["grid"], ops[0].q)
        self.m0 = tensors(src["mult"], ops[0].q)
        assert all(op.shift - 4 == self.shift for op in ops)
        assert torch.equal(self.q0, torch.cat([op.q for op in ops]))
        assert torch.equal(self.m0, torch.cat([op.mul for op in ops]))
        m = self.m0.view(-1, 1).float()
        self.step = torch.where(m < 0, -m / 16, m) * 2.0 ** (-self.shift)
        assert torch.equal(
            int_scale(self.step, self.shift)[0].reshape_as(self.m0), self.m0
        )
        self.scale = torch.nn.Parameter(
            torch.zeros_like(self.step), requires_grad=arm != "w"
        )
        self.norm = 1 / math.sqrt(self.q0.shape[1] * (2 ** (self.bits - 1) - 1))
        self.table = initial.get("alphabet")
        assert (self.table is None) == (zone == "transformer")
        q = self.q0.float()
        if self.table is None:
            self.levels = None
            self.low, self.high = -(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1
            left = right = self.unit = q.new_tensor(1.0)
        else:
            assert self.table.shape == (1 << self.bits,) and self.table.dtype == np.int8
            self.levels = tensors(self.table, self.q0).float()
            self.centers = (self.levels[1:] + self.levels[:-1]) / 2
            self.low, self.high = float(self.table[0]), float(self.table[-1])
            left, right = bounds(q, self.levels)
            self.unit = (left + right) * 0.5
        target, frac = fixed(decode_groups(teacher, n), self.shape)
        wt = tensors(target, q).reshape_as(q).float() * 2.0 ** (-frac) / self.step
        self.initial = q + (wt - q).clamp(min=-0.49 * left, max=0.49 * right)
        self.change = torch.nn.Parameter(torch.zeros_like(q), requires_grad=arm != "f")
        self.activate()
        assert torch.equal(self.code, self.q0) and torch.equal(self.mult, self.m0)

    @torch.no_grad()
    def packed(self):
        self.activate()
        record = encode(
            self.code,
            self.mult,
            self.shift,
            self.code.view(self.shape),
            self.bits,
            table=self.table,
        )
        actual = decode_groups(record, self.code.numel())
        for k, value in (("grid", self.code), ("mult", self.mult)):
            np.testing.assert_array_equal(actual[k], value.cpu().numpy())
        return record


class Frozen:
    """A fixed weight still passes a gradient to earlier trainable regions."""

    def __init__(self, entry, zone, ops):
        self.name = entry["name"].removesuffix(".weight")
        self.zone = zone
        self.ops = ops
        weights = []
        for op in ops:
            m = op.mul.reshape(-1, 1).float()
            weights.append(
                op.q.float() * torch.where(m < 0, -m / 16, m) * 2.0 ** (4 - op.shift)
            )
        self.value = torch.cat(weights).reshape(entry["shape"])

    def activate(self):
        return self.value if torch.is_grad_enabled() else None


class MixedReader(Output):
    """The same N7 graph is used for frozen and trainable readouts."""

    def __init__(self, net, names):
        self.net = net
        self.base = set(names)
        self.change = {}
        self.weights = {}

    def install(self, _):
        # All ten matrices are installed once by Student.install.
        pass

    def affine(self, name, integer, smooth=None):
        layer = self.net.layers[name]
        acts, scale = recode(integer, layer.g)
        y = layer.codes(acts, scale)
        if not torch.is_grad_enabled():
            return y, y.float() / U
        actual = effective(acts, scale, layer.g)
        x = actual.float() / U if smooth is None else ste(actual, smooth)
        return y, ste(y, F.linear(x, self.weights[name]))

    def select(self, q1, p1, q2, p2, cells, v):
        # Detach the selector input. Its local loss trains the two selector
        # projections without altering the established q,v objective upstream.
        _, _, mass = super().select(q1, p1.detach(), q2, p2.detach(), cells, v.detach())
        return p1 + p2, v, mass

    def regress(self, q, v, mass, site):
        """Local targets at a common teacher cell. Integer forward, separate head gradients."""
        q = (q.detach() * U).int()
        cell = (v.detach() * U).int().gather(1, site[..., None].expand(-1, -1, 24))
        chosen = rshift(q.long() * cell, P).int()
        z, g = self.affine(RD + "direct.0", chosen)
        z, g = self.activate(z, g, RD + "direct.1", 2048)
        a, ag = self.affine(RD + "direct.2", z, g)
        _, offset = self.affine(RD + "offset", chosen)
        v0 = a[..., 2:4]
        variance = v0.clamp_min(0) + interp(v0, self.net.lut["variance_softplus"], 4096)
        rho = rshift(interp(a[..., 4:5], self.net.lut["cross_tanh"], 4096), 15 - P)
        cross = rshift(
            rho * sqrt_floor(variance.long().prod(-1, keepdim=True).clamp_min(1)), P
        )
        raw = (mass.detach() * U).long()
        pi = signed_div(raw.gather(-1, site[..., None]) * U, raw.sum(-1, keepdim=True))
        query = torch.cat((q, variance, cross.int(), pi.int()), -1)
        _, logit = self.affine(RD + "confidence", query)
        return ag, offset, logit


class Student(Model):
    @torch.no_grad()
    def __init__(self, bank, net, scope, arm):
        self.net, self.bank, self.scope = net, bank, scope
        self.paths = {site: Route(net, site, "j") for site in net.scans}
        branches = {}
        for path in self.paths.values():
            for suffix, ops in path.layers.items():
                branches[bank.names[path.site + suffix]] = path, ops
        self.fields = bank.components(d.KEY)
        teacher = bank.components("w8_w8_w8_w8")
        self.blocks, self.routes, self.reader_blocks, self.active = {}, {}, {}, {}
        self.weights = {}
        for k, zone in bank.matrices.items():
            entry = bank.entries[k]
            if k in branches:
                self.routes[k], ops = branches[k]
            else:
                ops = [net.layers[entry["name"].removesuffix(".weight")]]
            if d.CODES[d.ZONES.index(zone)] in scope:
                layer = Projection(entry, zone, ops, self.fields[k], teacher[k], arm)
                self.active[k] = layer
            else:
                layer = Frozen(entry, zone, ops)
            if zone == "readout":
                self.reader_blocks[k] = layer
            else:
                self.blocks[k] = layer
        assert (
            len(self.blocks) == 53
            and len(self.routes) == 12
            and len(self.reader_blocks) == 10
        )
        assert len(self.active) == sum(
            {"b": 17, "s": 21, "t": 15, "r": 10}[c] for c in scope
        )
        self.teacher_site = Attention(
            net, [x.name for x in self.reader_blocks.values()]
        )
        self.params_w = [
            m.change for m in self.active.values() if m.change.requires_grad
        ]
        self.params_s = [m.scale for m in self.active.values() if m.scale.requires_grad]
        self.params = self.params_w + self.params_s

    def install(self):
        super().install()
        self.teacher_site.read.weights = {
            x.name: x.activate() for x in self.reader_blocks.values()
        }

    def backbone(self, rgb, check):
        if self.scope in ("t", "r"):
            self.install()
            return const(self.net.backbone(rgb))
        return super().backbone(rgb, check)

    def objective(self, x, target, idx, check=False):
        out = self.forward(x[idx], check=check)
        vector, rate = vector_loss(out, target[:4], idx, 0, False)
        if "r" not in self.scope:
            return vector, vector, rate
        q, v, mass = out
        prob = target[2][idx]
        reg = self.teacher_site.read.regress(q, v, mass, prob.argmax(-1))
        pred = (mass / mass.sum(-1, keepdim=True), *reg)
        truth = (prob, *(y[idx] for y in target[4:]))
        local = sum(
            (p - t).square().mean() / t.square().mean().clamp_min(1e-10)
            for p, t in zip(pred, truth, strict=True)
        )
        return vector + 0.25 * local, vector, rate


class Attention(Transformer):
    def __init__(self, net, names):
        self.net = net
        self.read = MixedReader(net, names)
        self.weights = {}


@torch.no_grad()
def teacher_targets(net, bank, x, target):
    """Read W8 reference vectors from the actual head, including confidence logits."""
    from adaptive.m04_local import Reader

    q, v, prob, score = target
    collected = []
    affine = net.affine
    for offset in range(0, len(x), d.BATCH):
        sl = slice(offset, offset + d.BATCH)
        j, m = net.transformer(net.backbone(x[sl]))
        values = {}

        def record(name, a, values=values):
            y = affine(name, a)
            if name in {RD + "direct.2", RD + "offset", RD + "confidence"}:
                values[name] = y.float() / U
            return y

        net.affine = record
        try:
            out = net.read(j, m)
        finally:
            del net.affine
        assert torch.equal(out["score"].float() / 32768, score[sl])
        assert torch.equal(out["selected"], prob[sl].argmax(-1))
        if offset == 0:
            check = Reader(net, bank, False).compare(j, m)
            assert torch.equal(check[0], q[sl]) and torch.equal(check[1], v[sl])
            assert torch.equal(check[2] / check[2].sum(-1, keepdim=True), prob[sl])
        collected.append([values[RD + k] for k in ("direct.2", "offset", "confidence")])
    assert not int(net.counts[:, 0].sum())
    return tuple(torch.cat(rows) for rows in zip(*collected, strict=True))
