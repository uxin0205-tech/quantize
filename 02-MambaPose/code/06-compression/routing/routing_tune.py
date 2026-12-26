"""Train the six-bit pair index on the actual integer forward path."""

import argparse
import math
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from region_layout import read

from . import m04_qat
from .data import digest
from .feedback import centered
from .m04_data import prepare, receipt
from .m04_fit import Moments, mixture
from .routing_baseline import data
from .routing_check import check as exercise
from .routing_data import BATCHES, PARENT, PREVIOUS, ROOT, START, RoutingBank, base
from .routing_quant import choose, group_error, terms
from .scale6_codec import values
from .twin_codec import HEAD, unpack_pair
from .twin_data import decoding
from .twin_tune import is_twin
from .two_codec import decode_groups
from .two_data import ZONES, trained


def directions(bank, stats, k, fields, original):
    name = bank.entries[k]["name"]
    raw, mu = mixture(stats.gather(k), "flat")
    bias = name.endswith(".weight") and name[:-6] + "bias" in bank.names
    H = centered(raw, mu, original, bias).cuda().double()
    q = (
        torch.from_numpy(
            decode_groups(fields, math.prod(bank.entries[k]["shape"]))["grid"]
        )
        .cuda()
        .double()
    )
    if q.shape[1] * 2 != original:
        raise ValueError(("Wrong half width", name))
    return q, H


class Projection:
    """Gather the 46 splittable matrices into one batch of pair decisions."""

    @torch.no_grad()
    def __init__(self, bank):
        stats = Moments(bank)
        raw = bank.data(PARENT)
        start = bank.data("yplain")
        meta = read(PREVIOUS / "bank/half2/diagnostics.json")
        self.sections = {}
        tables = []
        old = []
        metric = []
        left = []
        cross = []
        offset = 0
        for k, r in meta.items():
            row = raw[k]
            if bool(r["pairs"]) != is_twin(row):
                raise ValueError("Different set of paired matrices")
            if not r["pairs"]:
                continue
            mult = row["mult"]
            ids = mult[HEAD:].view(np.uint8) & 63
            t = values(mult[:HEAD]).reshape(64, 2)
            if not np.array_equal(t[ids].reshape(-1), values(start[k]["mult"])):
                raise ValueError("Different initial multipliers")
            q, H = directions(bank, stats, k, start[k], r["original"])
            g, l, c = terms(q, H)
            if len(g) != len(ids) or len(l) != len(c):
                raise ValueError("Missing half-group metrics")
            self.sections[k] = slice(offset, offset + len(ids))
            tables.append(
                torch.as_tensor(t, dtype=torch.float64, device="cuda").expand(
                    len(ids), 64, 2
                )
            )
            old.append(torch.as_tensor(ids, dtype=torch.long, device="cuda"))
            metric.append(g)
            left.append(l + offset)
            cross.append(c)
            offset += len(ids)
        self.table = torch.cat(tables)
        self.start = torch.cat(old)
        self.metric = torch.cat(metric)
        self.left = torch.cat(left)
        self.cross = torch.cat(cross)
        self.original = self.values(self.start)
        if (len(self.start), len(self.sections)) != (251456, 46) or not (
            self.original > 0
        ).all():
            raise ValueError("Wrong number of paired variables")

    def values(self, ids):
        return self.table.gather(1, ids[:, None, None].expand(-1, 1, 2))[:, 0]

    def project(self, target, rule):
        if rule == "e":
            return choose(target, self.table, self.start)
        if rule == "g":
            return choose(target, self.table, self.start, self.metric)
        if rule == "b":
            return choose(
                target, self.table, self.start, self.metric, self.left, self.cross
            )
        raise ValueError(rule)

    @torch.no_grad()
    def diagnose(self, target):
        local = self.project(target, "g")
        joint = self.project(target, "b")
        args = (target, self.table, self.metric, self.left, self.cross)
        g, u = group_error(*args, local)
        b, v = group_error(*args, joint)
        if not torch.isfinite(v).all() or torch.any(v > u + 1e-7 * (1 + u.abs())):
            raise ArithmeticError("Increased four-half cost")
        return {
            "blocks": len(self.left),
            "improved": int((v < u).sum()),
            "separate": float(g),
            "coupled": float(b),
            "changed_indices": int((local != joint).sum()),
        }


class Projected(m04_qat.Student):
    def __init__(self, bank, net, key, temporal, *, projection, rule):
        super().__init__(bank, net, key, temporal)
        self.map = projection
        self.rule = rule
        slots = defaultdict(list)
        for name, (k, _, _, off) in self.parts.items():
            slots[k].append((self.parts, name, off))
        for name, off in self.teacher_site.off.items():
            slots[self.teacher_site.groups[name][0]].append(
                (self.teacher_site.off, name, off)
            )
        for path in self.paths.values():
            for suffix, layers in path.eligible.items():
                k = bank.names[path.site + suffix]
                for layer in layers:
                    slots[k].append((path.offset, layer, path.offset[layer]))
        if sorted(id(o) for items in slots.values() for _, _, o in items) != sorted(
            map(id, self.params)
        ):
            raise ValueError("Unconnected pair gradients")
        self.offsets = torch.nn.Parameter(
            torch.zeros_like(projection.original, dtype=torch.float32)
        )
        self.params = [self.offsets]
        self.assign = []
        for k, items in slots.items():
            if k not in projection.sections:
                self.params.extend(o for _, _, o in items)
                continue
            section = projection.sections[k]
            start = section.start
            for mapping, field, off in items:
                if off.numel() % 2:
                    raise ValueError("Directional cut inside a pair")
                end = start + off.numel() // 2
                self.assign.append((mapping, field, slice(start, end), off.shape))
                start = end
            if start != section.stop:
                raise ValueError("Unassigned groups")
        if (
            not set(projection.sections) <= set(slots)
            or sum(p.numel() for p in self.params) != 506128
        ):
            raise ValueError("Unexpected parameter count")

    def forward(self, *args, **kwargs):
        with torch.no_grad():
            target = self.map.original * (1 + self.offsets.double())
            self.ids = self.map.project(target, self.rule)
            exact = (self.map.values(self.ids) / self.map.original - 1).float()
        offset = exact + (self.offsets - self.offsets.detach())
        for mapping, name, sl, shape in self.assign:
            value = offset[sl].view(shape)
            mapping[name] = (
                (*mapping[name][:3], value) if mapping is self.parts else value
            )
        return super().forward(*args, **kwargs)

    @torch.no_grad()
    def save(self, key, methods, recipe, detail, images):
        prefix = methods[0][:2]
        detail = {**detail, "projection": self.rule}
        child = super().save(key, methods, recipe, detail, images)
        after = self.bank.components(child)
        parent = self.bank.data(PARENT)
        packed = {}
        diagnostic = {}
        for k, row in parent.items():
            actual = after[k]
            if k not in self.map.sections:
                packed[k] = actual
                continue
            mult = row["mult"].copy()
            old = mult[HEAD:].view(np.uint8)
            ids = self.ids[self.map.sections[k]].cpu().numpy().astype(np.uint8)
            diagnostic[k] = {
                "pairs": len(ids),
                "changed": int(((old & 63) != ids).sum()),
                "used": len(np.unique(ids)),
            }
            old[:] = (old & 192) | ids
            packed[k] = dict(row, mult=mult)
            unpacked = unpack_pair(packed[k])
            if unpacked.keys() != actual.keys() or any(
                not np.array_equal(unpacked[f], actual[f]) for f in actual
            ):
                raise ValueError(
                    ("Published assignment differs from integer training", k)
                )
        label = prefix + "x2"
        summary = self.map.diagnose(self.map.original * (1 + self.offsets.double()))
        spec = {
            "policy": self.rule,
            "expanded": child,
            "parent": PARENT,
            "expansion": {k: self.bank.info(k)["sha256"] for k in methods},
        }
        if not (self.bank.store / label).exists():
            self.bank.save(
                label,
                2,
                packed,
                spec,
                {"layers": diagnostic, "projection": summary},
                regions=list(ZONES),
            )
        if self.bank.info(label)["recipe"] != spec:
            raise ValueError("Wrong assignment provenance")
        return child


def inputs():
    return {
        "parent": base(),
        "files": {
            name: digest(Path(__file__).with_name("routing_" + name + ".py"))
            for name in ("tune", "check", "quant")
        },
    }


def tuned(bank, size):
    keys = [k for p in BATCHES[size] for k in [p + "x2", *trained(p).split("_")[:3]]]
    for k in keys:
        bank.data(k)
    return {"inputs": inputs(), "hashes": {m: bank.hashes[m] for m in keys}}


def validate(bank, size):
    if tuned(bank, size) != read(ROOT / f"{size}.json"):
        raise ValueError("Different projected calibration")


def main(size):
    torch.manual_seed(1240)
    prepare()
    bank = RoutingBank()
    if size != "probe" and (ROOT / f"{size}.json").is_file():
        validate(bank, size)
        return
    if read(ROOT / "parents.json") != base():
        raise ValueError("Changed parent")
    with decoding():
        if size == "probe":
            from infer import example

            from .m04_readout import load

            observed = exercise("cuda")
        projection = Projection(bank)
        if size == "probe":
            x = example("m04")
            indices = projection.start
            test = projection.original * (
                0.75 + 0.5 * torch.rand_like(projection.original)
            )
            diag = projection.diagnose(test)
            for rule in "egb":
                state = Projected(
                    bank,
                    load(bank, START),
                    START,
                    True,
                    projection=projection,
                    rule=rule,
                )
                out = state.forward(x, check=True)
                if not torch.equal(indices, state.ids):
                    raise ValueError("Starting weights changed")
                objective = (
                    out[0].square().mean()
                    + out[1].square().mean()
                    + out[2].square().mean()
                )
                objective.backward()
                if (
                    not torch.isfinite(state.offsets.grad).all()
                    or not state.offsets.grad.abs().max() > 0
                ):
                    raise ArithmeticError("No finite pair gradient")
                print(
                    rule,
                    len(state.params),
                    float(objective.detach()),
                    int((state.offsets.grad != 0).sum()),
                    flush=True,
                )
                del state, objective, out
            receipt(
                ROOT / "probe.json",
                {"test": observed, "diagnostic": diag, "inputs": inputs()},
            )
            print(observed, diag)
            return
        if read(ROOT / "probe.json")["inputs"] != inputs():
            raise ValueError("Different projection code")
        pixels, target, info = data(bank, 2048 if size == "small" else 8192)
        for p in BATCHES[size]:
            cls = partial(Projected, projection=projection, rule=p[1])
            with patch.object(m04_qat, "Student", cls):
                k = m04_qat.optimize(bank, START, p, "v", 8, pixels, target, info, 32)
            if k != trained(p):
                raise ValueError("Unexpected calibration")
            print(
                "Stored",
                p,
                bank.info(p + "x2")["sha256"],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    receipt(ROOT / f"{size}.json", tuned(bank, size))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=("probe", "small", "large"))
    main(p.parse_args().size)
