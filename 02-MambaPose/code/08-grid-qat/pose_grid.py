"""Train all M04 W4 projections against their actual integer forward kernels.

Only the training shadow update unit changes in the local-width experiments.
There is no extra table, per-weight scale or floating-point side information
in an exported student. The integer alphabet remains that of its parent.
"""

import math

import numpy as np
import torch

from adaptive.grids import encode
from adaptive.m04_block import Adjust, Output
from adaptive.m04_qat import Student
from adaptive.m04_scan_fit import Scan
from bitstorage import decode_groups
from integer_ops import fixed
from region_fit import int_scale

from .pose_plan import LIMIT, ZONES, policy


def ste(value, tangent):
    return value.detach() + (tangent - tangent.detach())


def tensors(source, like):
    return torch.as_tensor(np.ascontiguousarray(source), device=like.device)


def bounds(grid, alphabet):
    """Distances to left and right neighbours, using one-sided widths at both ends."""
    idx = torch.searchsorted(alphabet, grid.contiguous())
    if (idx >= len(alphabet)).any() or not torch.equal(grid, alphabet[idx]):
        raise ValueError("An initial code is outside its region table")
    edges = alphabet.diff()
    left = edges[(idx - 1).clamp_min(0)]
    right = edges[idx.clamp_max(len(edges) - 1)]
    return left, right


class Matrix:
    """Parameterize a full logical tensor, including all directions of a scan."""

    def __init__(self, entry, zone, ops, initial, teacher, recipe):
        self.zone, self.ops, self.cfg = zone, ops, recipe
        self.shape = tuple(entry["shape"])
        self.name = entry["name"].removesuffix(".weight")
        n = math.prod(self.shape)
        src = decode_groups(initial, n)
        self.shift = int(src["shift"].item())
        self.q0 = tensors(src["grid"], ops[0].q)
        self.m0 = tensors(src["mult"], ops[0].q)
        if (
            any(v.shift - 4 != self.shift for v in ops)
            or self.q0.numel() != n
            or not torch.equal(self.q0, torch.cat([v.q for v in ops]))
            or not torch.equal(self.m0, torch.cat([v.mul for v in ops]))
        ):
            raise ValueError(("Direction alignment", self.name))
        m = self.m0.view(-1, 1).float()
        self.step = torch.where(m < 0, -m / 16, m) * 2.0 ** (-self.shift)
        if not torch.equal(
            int_scale(self.step, self.shift)[0].reshape_as(self.m0), self.m0
        ):
            raise ValueError(("Multiplier is not on the deployment grid", self.name))
        self.scale = torch.nn.Parameter(
            torch.zeros_like(self.step), requires_grad=recipe["vary_step"]
        )
        self.norm = 1 / math.sqrt(self.q0.shape[1] * 7)
        self.table = initial.get("alphabet")
        q = self.q0.float()
        if self.table is None:
            self.levels = None
            self.low, self.high = -8.0, 7.0
            left = right = q.new_tensor(1.0)
            self.unit = left
        else:
            if self.table.shape != (16,) or self.table.dtype != np.int8:
                raise ValueError("Expected a four-bit integer alphabet")
            self.levels = tensors(self.table, self.q0).float()
            self.centers = (self.levels[1:] + self.levels[:-1]) / 2
            self.low, self.high = float(self.table[0]), float(self.table[-1])
            left, right = bounds(q, self.levels)
            local = (left + right) / 2
            self.unit = local.mean()
            if zone in recipe["local"]:
                self.unit = local
                if recipe["misalign"]:
                    self.unit = local.flatten().roll(n // 2).view_as(local)
        target, frac = fixed(decode_groups(teacher, n), self.shape)
        u = tensors(target, self.q0).reshape_as(q).float() * 2.0 ** (-frac) / self.step
        self.initial = q + (u - q).clamp(min=-0.49 * left, max=0.49 * right)
        self.change = torch.nn.Parameter(
            torch.zeros_like(q), requires_grad=recipe["vary_weight"]
        )
        self.activate()
        if not torch.equal(self.code, self.q0) or not torch.equal(self.mult, self.m0):
            raise ValueError(("Forward initialization drift", self.name))

    def activate(self):
        target = 1 + self.scale
        m, step = int_scale(self.step * target.detach(), self.shift)
        ratio = ste(step / self.step, target * self.norm)
        if self.cfg["fixed_code"]:
            q = self.q0.float()
        else:
            z = (self.initial + self.change * self.unit) / ratio
            detached = z.detach()
            if self.levels is None:
                grid = detached.round().clamp(self.low, self.high)
            else:
                grid = self.levels[torch.bucketize(detached.contiguous(), self.centers)]
            q = ste(grid, z * ((detached > self.low) & (detached < self.high)))
        self.code = q.detach().to(torch.int8).contiguous()
        self.mult = m.reshape_as(self.m0).contiguous()
        for layer, code, mul in zip(
            self.ops,
            self.code.chunk(len(self.ops)),
            self.mult.chunk(len(self.ops)),
            strict=True,
        ):
            if layer.q.shape != code.shape or layer.mul.shape != mul.shape:
                raise ValueError("Direction shape changed")
            layer.q.copy_(code)
            layer.mul.copy_(mul)
        if torch.is_grad_enabled():
            return (q * ratio * self.step).reshape(self.shape)
        return None

    @torch.no_grad()
    def packed(self):
        self.activate()
        record = encode(
            self.code,
            self.mult,
            self.shift,
            self.code.view(self.shape),
            4,
            table=self.table,
        )
        if any(a.dtype.kind not in ("i", "u") for a in record.values()):
            raise ValueError("Floating point deployment payload")
        check = decode_groups(record, self.code.numel())
        if not (
            np.array_equal(check["grid"], self.code.cpu().numpy())
            and np.array_equal(check["mult"], self.mult.cpu().numpy())
        ):
            raise ValueError("Packed codebook assignment changed")
        return record

    @torch.no_grad()
    def metric(self):
        n = self.code.numel()
        nm = self.mult.numel()
        moved = int((self.code != self.q0).sum())
        mult = int((self.mult != self.m0).sum())

        def value(q, m):
            m = m.view(-1, 1).int()
            return q.int() * torch.where(m < 0, -m, 16 * m)

        changed = int((value(self.code, self.mult) != value(self.q0, self.m0)).sum())
        return {
            "count": n,
            "groups": nm,
            "changed_codes": moved,
            "changed_multipliers": mult,
            "changed_values": changed,
            "mean_unit": self.unit.mean().item(),
            "std_unit": self.unit.std(correction=0).item(),
            "saturated_offset": int((self.scale.abs() >= LIMIT).sum()),
        }


class Transformer(Adjust):
    def __init__(self, net, bank):
        self.net = net
        self.read = Output(net, bank)
        self.weights = {}

    def install(self):
        # Model.install has already written all 53 matrices before the first layer.
        pass


class Route(Scan):
    def install(self):
        # The directional projections of each logical matrix use the same encoding.
        pass


class Model(Student):
    @torch.no_grad()
    def __init__(self, bank, net, arm):
        self.net, self.bank, self.cfg = net, bank, policy(arm)
        self.teacher_site = Transformer(net, bank)
        self.paths = {site: Route(net, site, "j") for site in net.scans}
        branches = {}
        for path in self.paths.values():
            for suffix, group in path.layers.items():
                branches[bank.names[path.site + suffix]] = path, group
        ref = bank.components("w8_w8_w8_w8")
        self.fields = bank.components(self.cfg["source"])
        self.direct = {}
        self.routes = {}
        self.blocks = {}
        self.weights = {}
        self.params_w = []
        self.params_s = []
        for k, z in bank.matrices.items():
            if z not in ZONES:
                continue
            e = bank.entries[k]
            name = e["name"].removesuffix(".weight")
            if k in branches:
                path, ops = branches[k]
                self.routes[k] = path
            else:
                ops = [net.layers[name]]
                self.direct[k] = name
            matrix = Matrix(e, z, ops, self.fields[k], ref[k], self.cfg)
            self.blocks[k] = matrix
            if matrix.change.requires_grad:
                self.params_w.append(matrix.change)
            if matrix.scale.requires_grad:
                self.params_s.append(matrix.scale)
        if (
            len(self.blocks) != 53
            or len(self.routes) != 12
            or len(self.paths) != 4
            or sum(x.q0.numel() for x in self.blocks.values()) != 12994160
            or sum(x.m0.numel() for x in self.blocks.values()) != 254672
        ):
            raise ValueError("Wrong M04 parameter layout")
        self.params = [*self.params_w, *self.params_s]

    def install(self):
        self.weights = {}
        self.teacher_site.weights = {}
        for path in self.paths.values():
            path.weights = {}
        for k, matrix in self.blocks.items():
            value = matrix.activate()
            if k in self.routes:
                route = self.routes[k]
                for j, op in enumerate(matrix.ops):
                    route.weights[op] = (
                        None if value is None else value.reshape(-1, op.n, op.c)[j]
                    )
            elif matrix.zone == "transformer":
                self.teacher_site.weights[matrix.name] = value
            else:
                self.weights[matrix.name] = value
                if matrix.name.endswith(".phase_mixer"):
                    self.paths[matrix.name.removesuffix(".phase_mixer")].phase = value

    def clamp_steps(self):
        with torch.no_grad():
            for p in self.params_s:
                p.clamp_(-LIMIT, LIMIT)

    def safety(self):
        if any(int(p.counts[0]) for p in self.paths.values()) or int(
            self.net.counts[:, 0].sum()
        ):
            raise ArithmeticError("SS2D overflow")
        return [int(p.counts[1]) for p in self.paths.values()]
