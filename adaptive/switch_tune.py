"""Jointly learn hard weight-code switches and the paired multiplier index."""

import argparse
import math
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from bitstorage import pack
from infer import digest as output_digest
from infer import example
from region_layout import read

from . import m04_qat
from .data import digest
from .levels_features import entry_ids
from .levels_tune import Baseline, LevelTuning
from .m04_data import prepare, receipt
from .m04_readout import load
from .routing_baseline import data
from .routing_data import PARENT, START
from .routing_tune import Projection
from .switch_candidates import RULES, move
from .switch_data import BATCHES, ROOT, THRESHOLD, SwitchBank, expanded, scripts
from .twin_codec import HEAD
from .twin_data import decoding, model
from .two_data import ZONES, trained


class Switches(LevelTuning):
    def __init__(self, bank, net, key, temporal, *, projection, method):
        super().__init__(bank, net, key, temporal, projection=projection, method="c")
        self.method = method
        self.params = [p for p in self.params if p is not self.intercept]
        self.intercept.requires_grad_(False)
        self.base = self.original.flatten().index_select(0, self.address)
        del self.address
        offset = 0
        self.groups = {}
        start = 0
        target = []
        indices = []
        for k in self.keys:
            row = self.fields[k]
            ids = entry_ids(row, math.prod(bank.entries[k]["shape"]))
            pos, _, nxt = move(ids, bank.moves[method][k])
            indices.append(offset + np.arange(len(pos)) * ids.shape[1] + pos)
            target.append(row["alphabet"][nxt])
            self.groups[k] = slice(start, start + len(pos))
            offset += ids.size
            start += len(pos)
        self.where = torch.from_numpy(np.concatenate(indices)).cuda()
        self.lower = self.base[self.where]
        self.change = (
            torch.from_numpy(np.concatenate(target)).cuda().float() - self.lower
        )
        if (
            (offset, start) != (12994160, 506128)
            or not (self.change != 0).all()
            or not (self.where.diff() > 0).all()
        ):
            raise ValueError("Ambiguous coefficient positions")
        self.gates = torch.nn.Parameter(torch.zeros_like(self.change))
        self.params.append(self.gates)
        if sum(p.numel() for p in self.params) != 2 * start:
            raise ValueError("Wrong number of switches and scale variables")

    def refresh(self):
        u = self.gates
        hard = (u > THRESHOLD).float()
        values = self.lower + self.change * (hard + (u - u.detach()))
        active = self.base.scatter(0, self.where, values)
        self.codes = {}
        for layer, raw in zip(self.layers, active.split(self.widths), strict=True):
            q = raw.view_as(layer.q)
            layer.q.copy_(q.detach())
            self.codes[layer] = q
        for name, (k, _, scale, shift) in self.teacher_site.groups.items():
            self.teacher_site.groups[name] = (
                k,
                self.codes[self.net.layers[name]],
                scale,
                shift,
            )

    def encoded(self, k, on):
        row = self.fields[k]
        ids = entry_ids(row, math.prod(self.bank.entries[k]["shape"]))
        pos, _, nxt = move(ids, self.bank.moves[self.method][k])
        ids[np.flatnonzero(on), pos[on]] = nxt[on]
        return pack(ids.astype(np.uint8) & 3, 2)

    @torch.no_grad()
    def save(self, key, methods, recipe, detail, images):
        prefix = methods[0][:2]
        bank = self.bank
        flags = (self.gates > THRESHOLD).cpu().numpy()
        for k, sl in self.groups.items():
            self.fields[k] = dict(self.fields[k], stream=self.encoded(k, flags[sl]))
            if k in self.teacher_site.initial:
                self.teacher_site.initial[k] = self.fields[k]
        extra = {
            "policy": self.method,
            "threshold": THRESHOLD,
            "candidates": digest(ROOT / "candidates.json"),
        }
        child = Baseline.save(self, key, methods, {**recipe, **extra}, detail, images)
        after = bank.components(child)
        reference = output_digest(self.net(images))
        packed = {}
        for k, row in bank.data(PARENT).items():
            actual = after[k]
            if k not in self.map.sections:
                packed[k] = actual
                continue
            mult = row["mult"].copy()
            words = mult[HEAD:].view(np.uint8)
            ids = self.ids[self.map.sections[k]].cpu().numpy().astype(np.uint8)
            words[:] = (words & 192) | ids
            packed[k] = dict(row, mult=mult, stream=actual["stream"])
            unpacked = expanded(packed[k])
            if actual.keys() != unpacked.keys() or any(
                not np.array_equal(x, actual[f]) for f, x in unpacked.items()
            ):
                raise ValueError("Different coefficients after folding")
        label = prefix + "x2"
        spec = {
            **extra,
            "expanded": child,
            "parent": PARENT,
            "input": bank.hashes[PARENT],
            "components": {m: bank.info(m)["sha256"] for m in methods},
        }
        stats = {"outputs": reference, "changed": int(flags.sum())}
        if not (bank.store / label).exists():
            bank.save(label, 2, packed, spec, stats, regions=list(ZONES))
        if (
            bank.info(label)["recipe"] != spec
            or output_digest(load(bank, model(label))(images)) != reference
        ):
            raise ValueError("Hard switch export changed output")
        bank.validate_run(prefix)
        return child


def probe(bank, projection):
    x = example("m04")
    baseline = output_digest(load(bank, START)(x))
    rows = {}
    for method in RULES:
        state = Switches(
            bank, load(bank, START), START, True, projection=projection, method=method
        )
        out = state.forward(x, check=True)
        if (
            not torch.equal(state.ids, projection.start)
            or output_digest(state.net(x)) != baseline
        ):
            raise ValueError("Changed switch origin")
        loss = sum(t.square().mean() for t in out)
        loss.backward()
        grad = state.gates.grad
        if grad is None or not torch.isfinite(grad).all():
            raise ValueError("Missing switch gradient")
        nonzero = {
            z: sum(
                int((grad[v] != 0).sum())
                for k, v in state.groups.items()
                if bank.matrices[k] == z
            )
            for z in ZONES
        }
        if not min(nonzero.values()):
            raise ValueError("Missing regional gradient")
        with torch.no_grad():
            state.gates.fill_(THRESHOLD)
            state.forward(x, check=True)
            if output_digest(state.net(x)) != baseline:
                raise ValueError("Switch must stay off at the threshold")
            state.gates.fill_(0.25)
            state.forward(x, check=True)
            changed = output_digest(state.net(x))
            if changed == baseline:
                raise ValueError("Perturbation produced no change")
            payload = bank.data("yplain").copy()
            expected = []
            for k, sl in state.groups.items():
                stream = state.encoded(k, np.ones(sl.stop - sl.start, dtype=bool))
                row = dict(payload[k], stream=stream)
                payload[k] = row
                ids = entry_ids(row, math.prod(bank.entries[k]["shape"]))
                expected.append(row["alphabet"][ids].ravel())
            check = bank.check(
                "j" + method + "x2",
                {
                    k: dict(v, stream=payload[k]["stream"]) if k in state.groups else v
                    for k, v in bank.data(PARENT).items()
                },
                ZONES,
            )
            actual = torch.cat([layer.q.flatten() for layer in state.layers])
            if (
                not torch.equal(
                    torch.from_numpy(np.concatenate(expected)).cuda(), actual
                )
                or sum(v["changed"] for v in check.values()) != 506128
            ):
                raise ValueError("Hard switch weights did not round trip")
        print(method, nonzero, flush=True)
        rows[method] = {"nonzero_gradients": nonzero, "all_changed_digest": changed}
        del state, loss, out
    return {
        "baseline": baseline,
        "cases": rows,
        "scripts": scripts(),
        "map": digest(ROOT / "candidates.json"),
    }


def record(bank, size):
    sig = read(ROOT / "probe.json")
    if sig["scripts"] != scripts() or sig["map"] != digest(ROOT / "candidates.json"):
        raise ValueError("Switch initialization changed")
    return {
        "probe": digest(ROOT / "probe.json"),
        "weights": {p: bank.validate_run(p) for p in BATCHES[size]},
    }


def validate(bank, size):
    if record(bank, size) != read(ROOT / (size + ".json")):
        raise ValueError("Wrong switch bank")


def run(size):
    torch.manual_seed(1240)
    prepare()
    bank = SwitchBank()
    if size != "probe" and (ROOT / (size + ".json")).exists():
        return validate(bank, size)
    with decoding():
        projection = Projection(bank)
        if size == "probe":
            receipt(ROOT / "probe.json", probe(bank, projection))
            return
        if read(ROOT / "probe.json")["scripts"] != scripts():
            raise ValueError("The switch test is out of date")
        pixels, target, info = data(bank, 2048 if size == "small" else 8192)
        for p in BATCHES[size]:
            student = partial(Switches, projection=projection, method=p[1])
            with patch.object(m04_qat, "Student", student):
                k = m04_qat.optimize(bank, START, p, "v", 8, pixels, target, info, 32)
            if k != trained(p):
                raise ValueError("Unexpected switch policy")
            print(
                "Stored",
                p,
                bank.info(p + "x2")["sha256"],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    receipt(ROOT / (size + ".json"), record(bank, size))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=("probe", *BATCHES))
    run(p.parse_args().size)
