"""Train the shared conditional code levels and the existing pair indices together."""

import argparse
import math
from collections import defaultdict
from functools import partial
from unittest.mock import patch
from weakref import proxy

import numpy as np
import torch

from infer import digest as output_digest
from region_layout import read

from . import m04_qat
from .data import digest
from .levels_data import BATCHES, LevelsBank, scripts
from .levels_features import ROOT, entry_ids
from .m04_data import prepare, receipt
from .m04_readout import load
from .m04_scan_fit import grid
from .routing_baseline import data
from .routing_data import PARENT, START
from .routing_tune import Projected, Projection
from .twin_codec import HEAD, unpack_pair
from .twin_data import decoding, model
from .two_data import ZONES, trained

Baseline = m04_qat.Student


class LevelTuning(Projected):
    """The table is differentiable during training and INT8 for every hard graph."""

    def __init__(self, bank, net, key, temporal, *, projection, method):
        super().__init__(bank, net, key, temporal, projection=projection, rule="e")
        self.method = method
        self.intercept = torch.nn.Parameter(torch.zeros((3, 16), device="cuda"))
        self.params.append(self.intercept)
        if method == "c":
            self.slope = torch.zeros_like(self.intercept)
        else:
            self.slope = torch.nn.Parameter(torch.zeros_like(self.intercept))
            self.params.append(self.slope)

        # Match each serialized matrix with the exact sequence of graph layers.
        groups = defaultdict(list)
        for k, layer, _, _ in self.parts.values():
            groups[k].append(layer)
        for name, (k, *_) in self.teacher_site.groups.items():
            groups[k].append(net.layers[name])
        for path in self.paths.values():
            for suffix, layers in path.eligible.items():
                groups[bank.names[path.site + suffix]].extend(layers)
            # Keep the frozen scan inference and STE implementation intact.
            # Weak proxies avoid holding the training graph between trials.
            path.install = partial(
                type(self).install_scan, proxy(self), proxy(path), type(path).install
            )
        self.keys = sorted(groups)
        self.layers = []
        self.address = []
        widths = []
        features = []
        initial = []
        zones = []
        for row, k in enumerate(self.keys):
            orig = self.fields[k]
            ids = entry_ids(orig, math.prod(bank.entries[k]["shape"]))
            flat = ids.astype(np.int32).ravel() + 16 * row
            self.address.append(torch.from_numpy(flat))
            initial.append(orig["alphabet"].tolist())
            features.append(bank.features[method][k])
            zones.append(ZONES.index(bank.matrices[k]))
            if sum(layer.q.numel() for layer in groups[k]) != ids.size:
                raise ValueError("Wrong coefficient count")
            for layer in groups[k]:
                self.layers.append(layer)
                widths.append(layer.q.numel())
        if (
            len(self.keys) != 53
            or len(set(self.layers)) != len(self.layers)
            or sum(widths) != 12994160
        ):
            raise ValueError(("Incomplete grids", len(self.keys), sum(widths)))
        self.widths = tuple(widths)
        self.address = torch.cat(self.address).cuda()
        self.original = torch.tensor(initial, device="cuda", dtype=torch.float32)
        self.features = torch.tensor(features, device="cuda", dtype=torch.float32)
        self.zone = torch.tensor(zones, device="cuda", dtype=torch.long)
        hard = self.original.flatten().index_select(0, self.address).char()
        if not torch.equal(
            hard, torch.cat([layer.q.flatten() for layer in self.layers])
        ):
            raise ValueError("Directional shapes or original symbols disagree")

    def levels(self):
        step = self.intercept[self.zone] + self.slope[self.zone] * self.features
        real = self.original * (1 + step.clamp(-0.125, 0.125))
        new = real.detach().round().clamp(-127, 127)
        return new + (real - real.detach())

    def refresh(self):
        active = self.levels().flatten().index_select(0, self.address)
        gradients = {}
        for layer, raw in zip(self.layers, active.split(self.widths), strict=True):
            q = raw.view_as(layer.q)
            layer.q.copy_(q.detach())
            if torch.is_grad_enabled():
                gradients[layer] = q
        self.codes = gradients
        if torch.is_grad_enabled():
            for name, (k, _, scale, shift) in self.teacher_site.groups.items():
                layer = self.net.layers[name]
                self.teacher_site.groups[name] = (k, self.codes[layer], scale, shift)

    def term(self, layer, weight):
        # The legacy install already includes the exact hard code and the
        # gradient for its multiplier. Add only the derivative of the code.
        q = self.codes[layer]
        return weight + ((q - q.detach()) * grid(layer)).reshape_as(weight)

    def install(self):
        super().install()
        if torch.is_grad_enabled():
            for name, (_, op, _, _) in self.parts.items():
                self.weights[name] = self.term(op, self.weights[name])
                if name.endswith(".phase_mixer"):
                    self.paths[name.removesuffix(".phase_mixer")].phase = self.weights[
                        name
                    ]

    def install_scan(self, path, base):
        base(path)
        if torch.is_grad_enabled():
            for layer, w in path.weights.items():
                path.weights[layer] = self.term(layer, w)

    def forward(self, *args, **kwargs):
        self.refresh()
        return super().forward(*args, **kwargs)

    @torch.no_grad()
    def save(self, key, methods, recipe, detail, images):
        prefix = methods[0][:2]
        bank = self.bank
        bank.rules = {
            "policy": self.method,
            "intercept": self.intercept.tolist(),
            "slope": self.slope.tolist(),
        }
        # Render only the frozen rule. No real-valued calibration field is
        # included in the packed inference payload.
        updated = self.levels().char().cpu().numpy()
        diagnostics = {}
        for k, alpha in zip(self.keys, updated, strict=True):
            old = self.fields[k]
            self.fields[k] = dict(old, alphabet=alpha.copy())
            if k in self.teacher_site.initial:
                self.teacher_site.initial[k] = self.fields[k]
            first = old["alphabet"]
            ids = entry_ids(old, math.prod(bank.entries[k]["shape"]))
            diagnostics[k] = {
                "changed_levels": int((first != alpha).sum()),
                "changed_coefficients": int((first[ids] != alpha[ids]).sum()),
                "size": ids.size,
                "zone": bank.matrices[k],
            }
        child = Baseline.save(
            self, key, methods, recipe, {**detail, "policy": self.method}, images
        )
        reference = output_digest(self.net(images))
        after = bank.components(child)
        packed = {}
        for k, row in bank.data(PARENT).items():
            actual = after[k]
            if k not in self.map.sections:
                packed[k] = actual
                continue
            mult = row["mult"].copy()
            old = mult[HEAD:].view(np.uint8)
            ids = self.ids[self.map.sections[k]].cpu().numpy().astype(np.uint8)
            diagnostics[k].update(
                pairs=len(ids), changed_pairs=int(((old & 63) != ids).sum())
            )
            old[:] = (old & 192) | ids
            packed[k] = dict(row, mult=mult, alphabet=actual["alphabet"])
            plain = unpack_pair(packed[k])
            if plain.keys() != actual.keys() or any(
                not np.array_equal(plain[f], actual[f]) for f in actual
            ):
                raise ValueError("Incorrect folded multiplier or coefficient")
        label = prefix + "x2"
        spec = {
            "policy": self.method,
            "expanded": child,
            "parent": PARENT,
            "features": digest(ROOT / "features.json"),
            "input": bank.hashes[PARENT],
            "components": {k: bank.info(k)["sha256"] for k in methods},
        }
        stats = {"layers": diagnostics, "outputs": reference}
        if not (bank.store / label).exists():
            bank.save(label, 2, packed, spec, stats, regions=list(ZONES))
        if (
            bank.info(label)["recipe"] != spec
            or output_digest(load(bank, model(label))(images)) != reference
        ):
            raise ValueError("Final payload disagrees with hard training")
        bank.validate_run(prefix)
        return child


def probe(bank, projection):
    from infer import example

    x = example("m04")
    baseline = output_digest(load(bank, START)(x))
    report = {}
    for policy in "cwxp":
        state = LevelTuning(
            bank, load(bank, START), START, True, projection=projection, method=policy
        )
        out = state.forward(x, check=True)
        if (
            not torch.equal(state.ids, projection.start)
            or output_digest(state.net(x)) != baseline
        ):
            raise ValueError("Changed starting network")
        objective = sum(t.square().mean() for t in out)
        objective.backward()
        observed = {}
        params = {"intercept": state.intercept}
        if policy != "c":
            params["slope"] = state.slope
        for name, p in params.items():
            if (
                p.grad is None
                or not torch.isfinite(p.grad).all()
                or not (p.grad.abs().amax(1) > 0).all()
            ):
                raise ValueError(("Failed conditional derivative", policy, name))
            observed[name] = (p.grad != 0).sum(1).tolist()
        with torch.no_grad():
            # Set the maximum allowed displacement in opposing directions
            # before comparing all three integer graph segments again.
            state.intercept.copy_(
                torch.linspace(-0.25, 0.25, 16, device="cuda").expand_as(
                    state.intercept
                )
            )
            if policy != "c":
                state.slope.copy_(-state.intercept)
            state.forward(x, check=True)
            perturbed = output_digest(state.net(x))
            if torch.equal(state.original, state.levels()) or perturbed == baseline:
                raise ValueError("No reaction to nonzero code changes")
        print(policy, observed, flush=True)
        report[policy] = {"derivatives": observed, "perturbed": perturbed}
        del state, objective, out
    return {
        "baseline": baseline,
        "directions": report,
        "features": digest(ROOT / "features.json"),
        "scripts": scripts(),
    }


def record(bank, size):
    sig = read(ROOT / "probe.json")
    if sig["scripts"] != scripts() or sig["features"] != digest(ROOT / "features.json"):
        raise ValueError("Changed conditional arithmetic")
    return {
        "probe": digest(ROOT / "probe.json"),
        "weights": {p: bank.validate_run(p) for p in BATCHES[size]},
    }


def validate(bank, size):
    if record(bank, size) != read(ROOT / (size + ".json")):
        raise ValueError("Different fitted tables")


def run(size):
    torch.manual_seed(1240)
    prepare()
    bank = LevelsBank()
    if size != "probe" and (ROOT / (size + ".json")).is_file():
        return validate(bank, size)
    with decoding():
        projection = Projection(bank)
        if size == "probe":
            receipt(ROOT / "probe.json", probe(bank, projection))
            return
        if read(ROOT / "probe.json")["scripts"] != scripts():
            raise ValueError("The signed-level test is out of date")
        pixels, target, info = data(bank, 2048 if size == "small" else 8192)
        for p in BATCHES[size]:
            student = partial(LevelTuning, projection=projection, method=p[1])
            with patch.object(m04_qat, "Student", student):
                k = m04_qat.optimize(bank, START, p, "v", 8, pixels, target, info, 32)
            if k != trained(p):
                raise ValueError("Unexpected configuration")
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
