"""Common source, corrected calibration labels, identical covariance samples and integer packing."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from adaptive import fit, full, grids, storage
from bitstorage import decode_groups
from final06.protocol import ROOT, read, sha, write
from final06.system_eval import HERE, lock
from pack_model import fold_norms, release
from region_fit import coded, grid_options, int_scale, original, scale_shift, ternary
from study27 import baseball, calibrate
from weight_grid import span

from .design import BITS, OUT, SEED, TRITS, Z, alias, specification

MOMENTS = calibrate.CAL / "correct/moments_1220"
FEEDBACK = {m: full.RECIPES[m[0]] for m in BITS if len(m) == 2 and m[0] in "plht"}


# Some initializers are intermediate weights, not competitors.
WIDTHS = {**BITS, **{p + m[1]: BITS[m] for m, (p, _) in FEEDBACK.items()}}


class LocalBank(storage.Bank):
    minimum_bits = 2

    def __init__(self):
        super().__init__("s16")
        self.root = OUT
        self.store = OUT / "bank"
        self.store.mkdir(parents=True, exist_ok=True)


def register():
    if lock() != read(HERE / "sources.json"):
        raise ValueError("System or data changed")
    origin = ROOT / "runs/s16/regions/bank/bank.json"
    original_sources = read(origin)["reference_sha256"]
    legacy = ROOT.parent / "yolo/yolo_quantize/src/yolo_quantize"
    if any(sha(legacy / key) != v for key, v in original_sources.items()):
        raise ValueError("Unexpected legacy quantizer sources")
    files = [
        HERE / "sources.json",
        MOMENTS / "summary.json",
        calibrate.CAL / "labels.json",
        ROOT / "adaptive/data.py",
        ROOT / "region_fit.py",
        ROOT / "s16_integer.py",
        ROOT / "integer_ops.py",
        ROOT / "final06/s16_study.py",
        ROOT / "final06/b1.py",
        ROOT / "region_dev.py",
        origin,
        *(
            ROOT / f"adaptive/{s}.py"
            for s in ("full", "fit", "grids", "feedback", "survey", "storage", "dev")
        ),
    ]
    v = {
        "design": specification(),
        "sources": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "legacy": original_sources,
        "code": {
            s: sha(Path(__file__).with_name(s)) for s in ("design.py", "calibration.py")
        },
    }
    write(OUT / "design.json", v)
    if read(calibrate.CAL / "labels.json")["reader"] != sha(ROOT / "adaptive/data.py"):
        raise ValueError("Calibration labels not verified")
    return sha(OUT / "design.json")


def exact_ternary(fmt, weight):
    """Run the original TWN routine in a fixed CPU order, audit against an independent optimum."""
    source = weight.detach().cpu()
    q, mult, shift, scale = ternary(fmt, "exact", source)
    repeat = ternary(fmt, "exact", source)
    if not (
        torch.equal(q, repeat[0])
        and torch.equal(mult, repeat[1])
        and shift == repeat[2]
    ):
        raise ValueError("Unstable offline ternary fit")
    a = source.numpy().astype(np.float64).reshape(-1)
    b = q.numpy().astype(np.float64).reshape(-1)
    ordered = np.sort(np.abs(a))[::-1]
    optimum = np.max(np.cumsum(ordered) ** 2 / np.arange(1, len(a) + 1))
    achieved = np.sum(a * b) ** 2 / max(1, np.count_nonzero(b))
    gap = float((optimum - achieved) / max(1e-30, np.sum(a * a)))
    if not -1e-9 <= gap <= 1e-5:
        raise ArithmeticError(("Ternary fit failed its independent bound", gap))
    return (
        q.to(weight.device),
        mult.to(weight.device),
        shift,
        scale.to(weight.device),
    ), {"relative_optimum_gap": gap}


def group_ternary(x):
    """Choose a nonzero support per group, then fit a representable scale and snap."""
    device = x.device
    x = x.cpu()
    values = x.abs().sort(dim=1, descending=True).values
    count = torch.arange(1, values.size(1) + 1, device=x.device)
    sums = values.cumsum(1)
    k = (sums.square() / count).argmax(1, keepdim=True)
    best = (sums.gather(1, k) / (k + 1)).clamp_min(1e-10)
    shift = scale_shift(best)
    m, s = int_scale(best, shift)
    q = (x / s).round().clamp(-1, 1).char()
    return q.to(device), m.to(device), shift, s.to(device)


def put(bank, named, ref, name, method, fields, approx, mu, g, store, diag, info):
    z = bank.matrices[ref]
    error = named[name].detach() - approx
    store[method][ref] = fields
    if name[:-6] + "bias" in named:
        k, b = fit.correct_bias(bank, name, named, error, mu, g, "s16")
        store[method][k] = b
    diag[method][name] = {
        **info,
        "zone": z,
        "sse": float(error.square().sum()),
        "squared": float(named[name].detach().square().sum()),
    }


def save(bank, methods, store, diag, design):
    for m in methods:
        v = bank.save(
            alias(m),
            WIDTHS[m],
            store[m],
            {"method": m, "seed": SEED, "protocol": design},
            diag[m],
            list(Z),
        )
        print("saved", m, v["sha256"][:14], flush=True)


def model_and_stats(bank):
    torch.manual_seed(SEED)
    model, digest, _ = release("s16")
    stats = fit.Moments(MOMENTS)
    if (
        digest != stats.report["source"]
        or digest != bank.header["release_or_addon_sha256"]
        or fold_norms(model) != bank.header["folded_bn"]
        or stats.report["seed"] != SEED
    ):
        raise ValueError("Changed YOLO source")
    return model, stats


def pending(bank, methods, design):
    todo = []
    for m in methods:
        if (bank.store / alias(m)).exists():
            if bank.info(alias(m))["recipe"]["protocol"] != design:
                raise ValueError("Bank belongs to another protocol")
        else:
            todo.append(m)
    return todo


@torch.no_grad()
def simple(bank, design):
    """Refit even the legacy methods with the same corrected moments for bias correction."""
    todo = pending(bank, [m for m in WIDTHS if m not in FEEDBACK and m != "w8"], design)
    if not todo:
        return
    model, stats = model_and_stats(bank)
    named = dict(model.named_parameters())
    widths = {
        name: span(w, name, "s16")
        for name, w in named.items()
        if name in bank.names and bank.names[name] in bank.matrices
    }
    books = fit.tables(bank, named, widths, Z, list(range(2, 8)))
    fmt, qat, sd = original()
    store, diag = defaultdict(dict), defaultdict(dict)
    for index, key in enumerate(bank.matrices):
        name = bank.entries[key]["name"]
        w = named[name].detach().float().contiguous()
        z = bank.matrices[key]
        views, g = stats.gather(key)
        center = name[:-6] + "bias" in named
        H, mu = fit.mix(views, "mixed", center)
        Hg, mg = fit.mix(views, "global", center)
        d = widths[name]
        x = w.view(-1, d)
        k = H.shape[0] // g
        energy = grids.original_shape(
            H.diagonal(dim1=1, dim2=2)[:, None, :].expand(-1, x.size(0) // (g * k), -1),
            g,
            k,
        )
        if energy.shape != x.shape:
            raise ValueError((name, energy.shape, x.shape))
        initial = {}
        for bits in (3, 4, 5, 6, 7, "sd4"):
            for method, grid, info in grid_options(fmt, qat, sd, x, energy, bits, 24):
                q, m, expo, s = grid
                if method.startswith("w"):
                    initial[int(method[1])] = (q, s, expo)
                if method not in todo:
                    continue
                if method == "w3":
                    fields = grids.encode(q, m, expo, w, 3)
                    approx = (q * s).view_as(w)
                else:
                    fields, approx = coded(w, grid, method, sd)
                put(
                    bank,
                    named,
                    key,
                    name,
                    method,
                    fields,
                    approx,
                    mu,
                    g,
                    store,
                    diag,
                    info or {},
                )
        for method in TRITS[:3]:
            if method not in todo:
                continue
            if method == "exact":
                grid, stats_ternary = exact_ternary(fmt, w)
            else:
                grid, stats_ternary = ternary(fmt, method, w), {}
            fields, approx = coded(w, grid, method, sd)
            # trim.cut removes 79 unused person rows. Replicate only this scalar in
            # the pre-trim classifier so row 0 keeps one exact copy, no extra bits after trim.
            if fields["mult"].size == 1 and name in {
                f"graph.model.23.detect_head.one2one_cv3.{i}.2.weight" for i in range(3)
            }:
                fields["mult"] = np.repeat(fields["mult"], 80)
            put(
                bank,
                named,
                key,
                name,
                method,
                fields,
                approx,
                mu,
                g,
                store,
                diag,
                stats_ternary,
            )
        if "group" in todo:
            q, m, expo, s = group_ternary(x)
            put(
                bank,
                named,
                key,
                name,
                "group",
                grids.encode(q, m, expo, w, 2),
                (q * s).view_as(w),
                mu,
                g,
                store,
                diag,
                {},
            )
        for method in todo:
            if method in ("aware", "quad"):
                # Two aliases for zero yield strictly increasing cut points -0.5, 0, 0.5.
                # After fitting, store the actual ternary values as signed 2-bit codes.
                levels, factor = (
                    (np.array([-1, 0, 0, 1], dtype=np.int8), 1.2)
                    if method == "aware"
                    else books[z, 2]
                )
                init = initial[3]
                cov, mean = H, mu
            elif method[0] in "gfjn" and len(method) == 2:
                init = initial[WIDTHS[method]]
                levels, factor = (
                    books[z, WIDTHS[method]] if method[0] == "n" else (None, None)
                )
                cov, mean = (Hg, mg) if method[0] == "g" else (H, mu)
            else:
                continue
            bits = WIDTHS[method]
            q, m, s, expo, info = grids.optimize(
                w, *init, cov, g, bits, levels, factor, method[0] not in "gf"
            )
            fields = grids.encode(
                q, m, expo, w, bits, None if method == "aware" else levels
            )
            put(
                bank,
                named,
                key,
                name,
                method,
                fields,
                (q * s).view_as(w),
                mean,
                g,
                store,
                diag,
                info,
            )
        if index % 10 == 0:
            print("calibrated", index + 1, len(bank.matrices), name, flush=True)
    save(bank, todo, store, diag, design)


@torch.no_grad()
def feedback(bank, design):
    from adaptive.feedback import refine

    todo = pending(bank, FEEDBACK, design)
    if not todo:
        return
    model, stats = model_and_stats(bank)
    named = dict(model.named_parameters())
    with calibrate.isolated("correct"):
        items, proof = full.inputs_manifest(128, SEED)
    if proof["image_digest"] != stats.report["input_hash"]:
        raise ValueError("Unexpected calibration inputs")
    raw = full.collect(model, bank, items, SEED)
    store, diag = defaultdict(dict), defaultdict(dict)
    for index, key in enumerate(bank.matrices):
        name = bank.entries[key]["name"]
        w = named[name].detach().float().contiguous()
        views, g = stats.gather(key)
        block = raw.pop(name)
        if block[2] != 18432 or block[3] != g:
            raise ValueError((block[2], block[3]))
        d = span(w, name, "s16")
        center = name[:-6] + "bias" in named
        for alpha in (0.0, 0.5):
            H, mu = full.profile(block, alpha, center, d)
            full.consistency(H, mu, views, d, alpha, center)
            for m in todo:
                prefix, value = FEEDBACK[m]
                if value != alpha:
                    continue
                fields = bank.data(alias(prefix + m[1]))[key]
                table = fields.get("alphabet")
                q0, s0, shift = grids.decode(fields, w)
                q, mult, step, expo, info = refine(w, q0, s0, shift, H, BITS[m], table)
                packed = grids.encode(q, mult, expo, w, BITS[m], table)
                put(
                    bank,
                    named,
                    key,
                    name,
                    m,
                    packed,
                    (q * step).view_as(w),
                    mu,
                    g,
                    store,
                    diag,
                    info,
                )
        if index % 10 == 0:
            print("feedback", index + 1, len(bank.matrices), name, flush=True)
    save(bank, todo, store, diag, design)


def verify(bank, design):
    summary = {}
    for m in BITS:
        if m == "w8":
            continue
        method = alias(m)
        info = bank.info(method)
        if info["recipe"]["protocol"] != design:
            raise ValueError(m)
        arrays = bank.data(method)
        zones = {
            z: {"n": 0, "zeros": 0, "scales": 0, "raw": 0, "matrices": 0} for z in Z
        }
        for k, z in bank.matrices.items():
            shape = bank.entries[k]["shape"]
            obj = arrays[k]
            code = decode_groups(obj, int(np.prod(shape)))["grid"]
            if m in TRITS and not np.isin(code, [-1, 0, 1]).all():
                raise ValueError("Non-ternary payload")
            item = zones[z]
            item["matrices"] += 1
            item["n"] += code.size
            item["zeros"] += int(np.count_nonzero(code == 0))
            item["scales"] += obj["mult"].size
            item["raw"] += sum(a.nbytes for a in obj.values())
        if sum(r["matrices"] for r in zones.values()) != 153:
            raise ValueError(m)
        summary[m] = {"digest": info["sha256"], "zones": zones}
    write(OUT / "calibration.json", {"design": design, "models": summary})
    print("verified", len(summary), "methods", len(bank.matrices), "matrices")


def main():
    design = register()
    bank = LocalBank()
    with baseball.locations():
        with calibrate.isolated("correct"):
            _, manifest = full.inputs_manifest(128, SEED)
        if manifest["image_digest"] != read(MOMENTS / "summary.json")["input_hash"]:
            raise ValueError("Calibration manifest")
        simple(bank, design)
        torch.cuda.empty_cache()
        feedback(bank, design)
        verify(bank, design)


if __name__ == "__main__":
    main()
