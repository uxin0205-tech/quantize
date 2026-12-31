"""Fit missing Ball & Bat Head banks. Rebuild LSQ5, J4 and H4 as calibration controls."""

import math
import sys
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch
from head_plan import (
    CASES,
    ENGINE,
    LAYERS,
    NECK_CODE,
    ORIGIN,
    TRITS,
    WORK,
    ZONE,
    bank_path,
    sha,
)

sys.path[:0] = [str(ENGINE), str(NECK_CODE)]
from adaptive import fit, full, grids
from adaptive.feedback import refine
from bitstorage import decode_groups, pack
from experiment import full_stats, learned
from region_fit import original
from stepwise.calibration import LocalBank, model_and_stats, put
from stepwise.design import SEED
from weight_grid import span


class HeadBank(LocalBank):
    def __init__(self):
        super().__init__()
        self.store = WORK / "bank"
        self.store.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def lookup(self, name):
        target = self.store
        try:
            if name != "w8":
                self.store = bank_path(name).parent
            yield
        finally:
            self.store = target

    def data(self, name):
        with self.lookup(name):
            return super().data(name)

    def info(self, name):
        with self.lookup(name):
            return super().info(name)


def save(bank, name, fields, diag, **settings):
    assert name in CASES and name.startswith("b") and bank.store == WORK / "bank"
    recipe = dict(seed=SEED, source=sha(ORIGIN / "design.json"), **settings)
    if bank_path(name).exists():
        assert bank.info(name)["recipe"] == recipe
        return
    s = bank.save(name, CASES[name][1], fields, recipe, diag, [ZONE])
    print("Calibrated", name, s["sha256"][:12], flush=True)


def verify_control(bank, name, values):
    ref = {k: v for k, v in bank.data("v" + name).items() if bank.owners[k] == ZONE}
    assert ref.keys() == values.keys() and len(ref) == 2 * LAYERS
    for k, fields in ref.items():
        assert fields.keys() == values[k].keys()
        assert all(np.array_equal(a, values[k][t]) for t, a in fields.items()), (
            name,
            k,
        )
    print("Exact control match", name, len(ref), "tensors", flush=True)


def repack_trits(bank):
    for variant in TRITS:
        name = "b" + variant + "3"
        if variant == "trif" or bank_path(name).exists():
            continue
        source = "v" + variant
        fields = {}
        for k, v in bank.data(source).items():
            if bank.owners[k] != ZONE:
                continue
            if k not in bank.matrices:
                fields[k] = v
                continue
            size = math.prod(bank.entries[k]["shape"])
            orig = decode_groups(v, size)
            grid = orig["grid"]
            assert np.isin(grid, [-1, 0, 1]).all()
            fields[k] = dict(v, codec=np.array([3], np.int8), stream=pack(grid, 3))
            check = decode_groups(fields[k], size)
            assert all(np.array_equal(a, check[t]) for t, a in orig.items())
        save(bank, name, fields, {}, parent=source, repacked=True)


@torch.no_grad()
def calibrate(bank):
    repack_trits(bank)
    required = [m for m in CASES if m.startswith("b") and not bank_path(m).exists()]
    if not required:
        return
    model, stats = model_and_stats(bank)
    named = dict(model.named_parameters())
    fmt, qat, _ = original()
    use_cov = any(m in required for m in ("bh5", "btrif3"))
    raw = full_stats(model, bank, stats) if use_cov else {}
    storage, diag = defaultdict(dict), defaultdict(dict)
    for k, zone in bank.matrices.items():
        if zone != ZONE:
            continue
        name = bank.entries[k]["name"]
        w = named[name].detach().float().contiguous()
        d = span(w, name, "s16")
        x = w.view(-1, d)
        views, g = stats.gather(k)
        center = name[:-6] + "bias" in named
        inner, mu = fit.mix(views, "mixed", center)
        energy = grids.original_shape(
            inner.diagonal(dim1=1, dim2=2)[:, None, :].expand(
                -1, x.shape[0] // inner.shape[0], -1
            ),
            g,
            inner.shape[0] // g,
        )
        assert x.shape == energy.shape

        def record(code, fields, q, s, means, info, *, k=k, name=name, w=w, g=g):
            put(
                bank,
                named,
                k,
                name,
                code,
                fields,
                (q * s).view_as(w),
                means,
                g,
                storage,
                diag,
                info,
            )

        if "blsq6" in required or "blsq7" in required:
            for b in (5, 6, 7):
                q, m, shift, s, info = learned(fmt, qat, x, energy, b)
                record(
                    f"blsq{b}",
                    grids.encode(q, m.reshape(-1), shift, w, b),
                    q,
                    s,
                    mu,
                    info,
                )
        if not use_cov:
            continue
        block = raw.pop(name)
        assert block[2] == 18432 and block[3] == g
        outer, mu_full = full.profile(block, 0.5, center, d)
        full.consistency(outer, mu_full, views, d, 0.5, center)
        if "bh5" in required:
            for b in (4, 5):
                init = grids.decode(bank.data("vw" + str(b))[k], w)
                q, m, s, expo, info = grids.optimize(w, *init, inner, g, b, joint=True)
                start = grids.encode(q, m, expo, w, b)
                if b == 4:
                    record("bj4", start, q, s, mu, info)
                q, m, s, expo, info = refine(w, *grids.decode(start, w), outer, b)
                record(f"bh{b}", grids.encode(q, m, expo, w, b), q, s, mu_full, info)
        if "btrif3" in required:
            init = grids.decode(bank.data("vaware")[k], w)
            q, m, s, expo, info = refine(
                w, *init, outer, 2, np.array([-1, 0, 0, 1], np.int8)
            )
            assert q.abs().max() <= 1
            record("btrif3", grids.encode(q, m, expo, w, 3), q, s, mu_full, info)
    for name in ("lsq5", "j4", "h4"):
        if "b" + name in storage:
            verify_control(bank, name, storage.pop("b" + name))
    specs = {
        **{f"blsq{b}": {"steps": 24, "verified_control": "vlsq5"} for b in (6, 7)},
        "bh5": {
            "parent": "vw5",
            "roi_weight": 0.5,
            "cross_group": True,
            "verified_controls": ["vj4", "vh4"],
        },
        "btrif3": {"parent": "vaware", "roi_weight": 0.5, "cross_group": True},
    }
    for name in required:
        save(bank, name, storage[name], diag[name], **specs[name])
