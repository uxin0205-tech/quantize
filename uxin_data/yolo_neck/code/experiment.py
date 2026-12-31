"""Calibrate the missing Neck settings and score the requested integer policies."""

import math
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from plan import (
    AP,
    BACK_CODE,
    BASE,
    ENGINE,
    ORIGIN,
    TERNARY,
    WORK,
    bank_path,
    code,
    digest,
    jobs,
    key,
    read,
    result_path,
    settings,
)

sys.path[:0] = [str(ENGINE), str(BACK_CODE)]
from adaptive import fit, full, grids
from adaptive.data import CrossDomain
from adaptive.dev import Features
from adaptive.feedback import refine
from bitstorage import decode_groups, pack
from final06.protocol import write
from final06.s16_study import reduced
from measure import optimize
from region_fit import int_scale, original, scale_shift
from stepwise.calibration import LocalBank, model_and_stats, put, register
from stepwise.design import COLUMNS, SEED
from study27 import baseball, calibrate
from study27.control import current
from weight_grid import span


class StudyBank(LocalBank):
    """Read existing integer arrays in place. Save new ones only in our private bank."""

    def __init__(self):
        super().__init__()
        self.store = WORK / "bank"
        self.store.mkdir(exist_ok=True, parents=True)

    @contextmanager
    def lookup(self, name):
        target = self.store
        try:
            if name != "w8":
                self.store = bank_path(name).parent
            yield
        finally:
            self.store = target

    def info(self, name):
        with self.lookup(name):
            return super().info(name)

    def data(self, name):
        with self.lookup(name):
            return super().data(name)


def neck_inputs(bank, named, stats):
    for k, zone in bank.matrices.items():
        if zone != "neck":
            continue
        name = bank.entries[k]["name"]
        w = named[name].detach().float().contiguous()
        x = w.view(-1, span(w, name, "s16"))
        views, g = stats.gather(k)
        H, mu = fit.mix(views, "mixed", name[:-6] + "bias" in named)
        e = grids.original_shape(
            H.diagonal(dim1=1, dim2=2)[:, None, :].expand(
                -1, x.shape[0] // H.shape[0], -1
            ),
            g,
            H.shape[0] // g,
        )
        assert e.shape == x.shape
        yield k, name, w, x, e, mu, g


def save(bank, name, values, diag, **details):
    assert name.startswith("n") and bank.store == WORK / "bank"
    recipe = dict(seed=SEED, source=digest(ORIGIN / "design.json"), **details)
    if bank_path(name).exists():
        assert bank.info(name)["recipe"] == recipe
        return
    info = bank.save(name, int(name[-1]), values, recipe, diag, ["neck"])
    print(current(), "calibrated", name, info["sha256"][:12], flush=True)


def learned(fmt, qat, x, energy, b):
    spec = fmt.UniformWeightSpec(b)
    init = fmt._quantize_weight(x, spec).scales.detach().clone()
    init = torch.where(x.abs().amax(1) > 0, init, torch.full_like(init, 2e-8))
    shift = scale_shift(init)

    def snap(scale):
        m, s = int_scale(scale.reshape(-1, 1), shift)
        q = (x / s).round().clamp(spec.qmin, spec.qmax)
        return ((x - q * s).square() * energy).sum(1, keepdim=True), q.char(), m, s

    q, m, s, info = optimize(qat, spec, x, energy, init, snap)
    return q, m, shift, s, info


@torch.no_grad()
def fit_scales(bank, named, stats):
    fmt, qat, _ = original()
    store, diag = defaultdict(dict), defaultdict(dict)
    for k, name, w, x, e, mu, g in neck_inputs(bank, named, stats):
        # Refit LSQ5 as a positive control for LSQ6 and LSQ7.
        for b in (5, 6, 7):
            q, m, shift, s, info = learned(fmt, qat, x, e, b)
            f = grids.encode(q, m.reshape(-1), shift, w, b)
            put(
                bank,
                named,
                k,
                name,
                f"nlsq{b}",
                f,
                (q * s).view_as(w),
                mu,
                g,
                store,
                diag,
                info,
            )
    match_neck(bank, "lsq5", store.pop("nlsq5"))
    for method, values in store.items():
        save(bank, method, values, diag[method], steps=24)


def match_neck(bank, method, candidate):
    prior = {
        k: v for k, v in bank.data("v" + method).items() if bank.owners[k] == "neck"
    }
    assert set(prior) == set(candidate)
    assert sum(k in bank.matrices for k in prior) == 42
    for k, fields in candidate.items():
        assert fields.keys() == prior[k].keys() and all(
            np.array_equal(arr, prior[k][field]) for field, arr in fields.items()
        ), (method, k)
    print("Matched prior Neck weights and biases", method, len(candidate), flush=True)


@torch.no_grad()
def full_stats(model, bank, stats):
    with calibrate.isolated("correct"):
        items, proof = full.inputs_manifest(128, SEED)
    assert stats.report["input_hash"] == proof["image_digest"]
    return full.collect(model, bank, items, SEED)


@torch.no_grad()
def fit_h(bank, named, stats, raw):
    """Rebuild J4 and H4 as controls. H5 uses the same mixed statistics and no N/C weights."""
    store, diag = defaultdict(dict), defaultdict(dict)
    for k, name, w, x, _, _, g in neck_inputs(bank, named, stats):
        block = raw[name]
        views, groups = stats.gather(k)
        assert block[2] == 18432 and block[3] == groups == g
        center = name[:-6] + "bias" in named
        inner, mu_inner = fit.mix(views, "mixed", center)
        outer, mu_outer = full.profile(block, 0.5, center, x.shape[1])
        full.consistency(outer, mu_outer, views, x.shape[1], 0.5, center)
        for b in (4, 5):
            q0, s0, shift = grids.decode(bank.data("vw" + str(b))[k], w)
            q, m, s, expo, info = grids.optimize(
                w, q0, s0, shift, inner, g, b, joint=True
            )
            start = grids.encode(q, m, expo, w, b)
            if b == 4:
                put(
                    bank,
                    named,
                    k,
                    name,
                    "j4",
                    start,
                    (q * s).view_as(w),
                    mu_inner,
                    g,
                    store,
                    diag,
                    info,
                )
            q1, s1, shift1 = grids.decode(start, w)
            q, m, s, expo, info = refine(w, q1, s1, shift1, outer, b)
            fields = grids.encode(q, m, expo, w, b)
            put(
                bank,
                named,
                k,
                name,
                "nh" + str(b),
                fields,
                (q * s).view_as(w),
                mu_outer,
                g,
                store,
                diag,
                info,
            )
    match_neck(bank, "j4", store["j4"])
    match_neck(bank, "h4", store["nh4"])
    save(
        bank,
        "nh5",
        store["nh5"],
        diag["nh5"],
        parent="vw5",
        roi_weight=0.5,
        cross_group=True,
        verified_controls=["vj4", "vh4"],
    )


@torch.no_grad()
def trits(bank, named, stats, raw):
    for variant in TERNARY[:-1]:
        method = code("neck", variant, 3)
        if bank_path(method).exists():
            continue
        src = bank.data("v" + variant)
        values = {}
        for k, fields in src.items():
            if bank.owners[k] != "neck":
                continue
            if k not in bank.matrices:
                values[k] = fields
                continue
            size = math.prod(bank.entries[k]["shape"])
            decoded = decode_groups(fields, size)
            grid = decoded["grid"]
            assert np.isin(grid, [-1, 0, 1]).all()
            values[k] = dict(fields, codec=np.array([3], np.int8), stream=pack(grid, 3))
            check = decode_groups(values[k], size)
            assert all(np.array_equal(check[x], decoded[x]) for x in decoded)
        save(bank, method, values, {}, parent="v" + variant, repacked=True)
    if bank_path("ntrif3").exists():
        return
    store, diag = defaultdict(dict), defaultdict(dict)
    for k, name, w, x, _, _, g in neck_inputs(bank, named, stats):
        block = raw.pop(name)
        assert block[2] == 18432 and block[3] == g
        H, mu = full.profile(block, 0.5, name[:-6] + "bias" in named, x.shape[1])
        q0, s0, shift = grids.decode(bank.data("vaware")[k], w)
        q, m, s, expo, info = refine(
            w, q0, s0, shift, H, 2, np.array([-1, 0, 0, 1], np.int8)
        )
        assert q.abs().max() <= 1
        fields = grids.encode(q, m, expo, w, 3)
        put(
            bank,
            named,
            k,
            name,
            "ntrif3",
            fields,
            (q * s).view_as(w),
            mu,
            g,
            store,
            diag,
            info,
        )
    save(
        bank,
        "ntrif3",
        store["ntrif3"],
        diag["ntrif3"],
        parent="vaware",
        cross_group=True,
    )


@torch.inference_mode()
def evaluate(bank):
    data = CrossDomain()
    assert data.data == read(ORIGIN / "dev" / (BASE["neck"] + ".json"))["data"]
    for i, job in enumerate(jobs(), 1):
        zone, method, view = job
        path = result_path(*job)
        config = key(zone, method)
        if path.exists():
            old = read(path)
            assert (
                old["key"] == config
                and old["view"] == view
                and old["data"] == data.data
            )
            assert old["bank_hashes"] == {
                m: bank.info(m)["sha256"] for m in set(config.split("_"))
            }
            continue
        assert path.parent == WORK
        start = time.monotonic()
        print(current(), i, "start", config, view, flush=True)
        with TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp)
            net, record, meta = reduced(bank, config, folder)
            engine = Features(view == "mirror")
            engine.attach(net, tuple(config.split("_")[:2]), False)
            result = data.score(engine, folder)
            del net.head
            del net, engine
        metrics = result["metrics"]
        assert set(metrics) == set(COLUMNS) and all(
            0 <= v <= 100 for v in metrics.values()
        )
        write(path, dict(**record, view=view, data=data.data, one_class=meta, **result))
        print(
            current(),
            "AP",
            method,
            view,
            *(round(metrics[s], 5) for s in AP),
            round(time.monotonic() - start, 1),
            "s",
            flush=True,
        )


def measure():
    with baseball.locations():
        assert register() == digest(ORIGIN / "design.json")
        bank = StudyBank()
        extra = [
            code("neck", m, b)
            for m, b in settings("neck")
            if code("neck", m, b).startswith("n")
        ]
        if not all(
            bank_path(m).exists() for m in extra + [code("neck", t, 3) for t in TERNARY]
        ):
            model, stats = model_and_stats(bank)
            named = dict(model.named_parameters())
            if not all(bank_path(m).exists() for m in ("nlsq6", "nlsq7")):
                fit_scales(bank, named, stats)
            raw = {}
            if not bank_path("nh5").exists() or not bank_path("ntrif3").exists():
                raw = full_stats(model, bank, stats)
            if not bank_path("nh5").exists():
                fit_h(bank, named, stats, raw)
            trits(bank, named, stats, raw)
            del model, stats, named, raw
            torch.cuda.empty_cache()
        evaluate(bank)
