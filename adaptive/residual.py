"""S16 regression on the discrepancy between integer paths, including upstream errors."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import pad

from infer import network
from integer_ops import ONE
from region_layout import source
from weight_grid import encode_adaptive

from .data import SEED, batches_for, inputs_manifest, study
from .dev import Session
from .feedback import refine
from .grids import decode, encode
from .restore import bias_of
from .storage import policy
from .survey import Spatial

# Only fitting is floating-point. All observations come from Q11 integer tensors.
# Fraction of the teacher correction / apply holdout gate / update bias only.
OPTIONS = {
    "b": (0.35, True, True),
    "d": (0.50, False, False),
    "g": (0.50, True, False),
    "r": (0.85, True, False),
    "m": (0.25, True, False),
}


def scaled_codes(a, step, g):
    if step is None:
        if a.dtype != torch.uint8:
            raise TypeError("S16 input")
        return (a.int() * ONE + 127) // 255
    return (a.view(*step.shape, g).int() * step[..., None].int()).view_as(a)


def patches(op, x, ix, iy, iz):
    k, s, p = op.r, op.stride, op.padding
    if p:
        x = pad(x, (0, 0, p, p, p, p))
    windows = x.unfold(1, k, s).unfold(2, k, s)
    grouped = windows[ix, iy, iz].reshape(len(ix), op.n if op.depth else 1, -1)
    return grouped.transpose(0, 1).float() / ONE


class Probe:
    def __init__(self, seed):
        self.coordinates = Spatial(seed)
        self.stats = {}
        self.outputs = {}
        self.checked = {}
        self.hooks = []
        self.fold = None

    def attach(self, net, teacher):
        for name, op in net.layers.items():
            self.hooks.append((op, op.codes))

            def hook(a, step, call=op.codes, op=op, name=name):
                y = call(a, step)
                ix, iy, iz = self.coordinates.positions(*y.shape[1:3], y.device)
                target = y[ix, iy, iz]
                if teacher:
                    self.outputs[name] = target
                else:
                    actual = scaled_codes(a, step, op.g)
                    x = patches(op, actual, ix, iy, iz)
                    if name not in self.checked:
                        self.check(name, op, x, target)
                    residual = (self.outputs.pop(name) - target).float() / ONE
                    self.update(name, x, residual)
                return y

            op.codes = hook

    def close(self):
        for op, fn in self.hooks:
            op.codes = fn
        self.hooks.clear()

    def check(self, name, op, x, target):
        # Verify OIHW, grouping, implicit padding, recoding and bias shift against
        # the original Triton results on a sample of every convolution.
        m = op.mul.long()
        numer = op.q.long() * torch.where(m < 0, -m, m * 16)[:, None]
        w = numer.reshape(x.size(0), -1, x.size(2))
        z = (x[:, :4].double() * ONE) @ w.transpose(1, 2).double()
        tmp = z.transpose(0, 1).reshape(4, -1).round().long()
        reconstructed = (tmp + op.bias) >> op.shift
        self.checked[name] = (reconstructed != target[:4]).sum()

    def update(self, name, x, residual):
        g, n, _ = x.shape
        e = residual.reshape(n, g, -1).transpose(0, 1)
        z = pad(torch.cat([x, e], -1), (0, 1), value=1)
        mat = z.transpose(1, 2) @ z
        k = name, self.fold
        if k not in self.stats:
            self.stats[k] = mat
        else:
            self.stats[k] += mat

    def gather(self, teacher, student, items):
        self.attach(teacher, True)
        self.attach(student, False)
        try:
            for domain, rows in items.items():
                n = len(rows)
                if n % 4:
                    raise ValueError("Unequal split")
                k = 3 * n // 4
                for fold, images in enumerate((rows[:k], rows[k:])):
                    self.fold = fold
                    for pixels, boxes, _ in batches_for(domain, images):
                        self.coordinates.begin(domain, pixels.shape[-2:], boxes)
                        teacher(pixels)
                        student(pixels)
                        if self.outputs:
                            raise ValueError("Unpaired teacher activation")
                print(
                    "traced", domain, n, torch.cuda.max_memory_allocated(), flush=True
                )
        finally:
            self.close()
        failures = {k: int(v) for k, v in self.checked.items() if int(v)}
        if failures or len(self.checked) != len(student.layers):
            raise ArithmeticError(("Patch check", failures, len(self.checked)))
        return self.stats


def parts(gram, c, center):
    a = (gram + gram.transpose(1, 2)) / (2 * gram[:, -1:, -1:])
    u = a[:, :-1, -1]
    Q = a[:, :-1, :-1]
    if center:
        Q = Q - u.unsqueeze(1) * u.unsqueeze(2)
    h = Q[:, :c, :c].contiguous()
    diag = h.diagonal(dim1=-1, dim2=-2)
    diag.clamp_min_(0)
    diag.add_(0.03 * diag + 0.07 * diag.mean(-1, keepdim=True).clamp_min(1e-10))
    return h, Q[:, c:, :c].contiguous(), u[:, :c], u[:, c:]


def predict(gram, delta, db):
    """Exact mean reduction for a fixed input, relative to teacher-student error."""
    v = torch.cat([delta, db[:, :, None]], dim=-1)
    c = delta.shape[-1]
    quad = torch.cat((gram[:, :c], gram[:, -1:]), 1)
    quad = torch.cat((quad[:, :, :c], quad[:, :, -1:]), 2)
    cross = torch.cat((gram[:, c:-1, :c], gram[:, c:-1, -1:]), 2)
    return ((2 * cross - v @ quad) * v).sum(-1) / gram[:, -1:, -1]


def adapt(bank, components, k, cal, val, depth, methods):
    entry = bank.entries[k]
    name = entry["name"]
    shape = entry["shape"]
    device = cal.device
    original = components[k]
    table = original.get("alphabet")
    q0, s0, shift = decode(original, torch.empty(shape, device=device))
    m0 = torch.from_numpy(original["mult"]).to(device)
    weight = (q0 * s0).view(shape)
    g = cal.size(0)
    w = weight.view(g, shape[0] // g, -1)
    c = w.size(-1)
    bias = name[:-6] + "bias"
    center = bias in bank.names
    if center:
        bk, b = bias_of(bank, components, bias)
    H, R, mu, resid = parts(cal, c, center)
    candidates = {}
    result = {}
    for v in methods:
        trust, gate, bias_only = OPTIONS[v]
        request = (trust, bias_only)
        if request not in candidates:
            if bias_only:
                q, m, s = q0, m0, s0
            else:
                q, m, s, _, _ = refine(
                    weight,
                    q0,
                    s0,
                    shift,
                    H,
                    depth,
                    table,
                    sweeps=2,
                    inner=8,
                    extra=trust * R,
                )
            delta = (q * s).view_as(w) - w
            db = (
                (trust * resid - (delta * mu[:, None, :]).sum(-1))
                if center
                else torch.zeros_like(resid)
            )
            effect = predict(val, delta, db)
            candidates[request] = (q, m, db, effect)
        q, m, db, effect = candidates[request]
        enabled = effect > 0 if gate else torch.ones_like(effect, dtype=torch.bool)
        mask = enabled.reshape(-1, 1, 1)
        qnew = torch.where(
            mask, q.view(shape[0], -1, q.size(1)), q0.view(shape[0], -1, q.size(1))
        ).view_as(q0)
        mnew = torch.where(
            mask.squeeze(-1), m.view(shape[0], -1), m0.view(shape[0], -1)
        ).reshape(-1)
        values = {k: encode(qnew, mnew, shift, weight, depth, table)}
        if center:
            adjust = b + torch.where(enabled, db, 0).flatten()
            fields, _ = encode_adaptive(adjust, bias, "s16", permit_tail=False)
            values[bk] = {x: y for x, y in fields.items() if x != "tail"}
        result[v] = (
            values,
            {
                "rows": shape[0],
                "passed": int((effect > 0).sum()),
                "enabled": int(enabled.sum()),
                "forecast": float(effect[enabled].sum()),
                "changed": int((qnew != q0).sum()),
                "changed_steps": int((mnew != m0).sum()),
                "tested_positions": 4 * shape[0],
            },
        )
    return result


def fit(bank, items, manifest, teacher, key, job, methods, regions):
    arch = policy("s16", key)
    components = bank.components(key)
    targets = {v: {zone: job + v + zone[0] for zone in regions} for v in methods}
    pending = []
    for v, updates in targets.items():
        for z, m in updates.items():
            if not (bank.store / m).is_dir():
                pending.append(v)
            else:
                spec = bank.info(m)
                rec = spec["recipe"]
                if (spec["regions"], rec["student"], rec["images"], rec["option"]) != (
                    [z],
                    key,
                    manifest["image_digest"],
                    v,
                ):
                    raise ValueError("Changed checkpoint")
    pending = list(dict.fromkeys(pending))
    if pending:
        with TemporaryDirectory(dir=bank.root) as tmp:
            path = Path(tmp) / "student"
            bank.export(key, path)
            _, student = network(path)
            stats = Probe(manifest["seed"]).gather(teacher, student, items)
        for z in regions:
            tags = [v for v in pending if not (bank.store / targets[v][z]).is_dir()]
            if not tags:
                continue
            depth = bank.info(arch[z])["bits"]
            if depth not in range(3, 8):
                raise ValueError("3 to 7 bit student expected")
            values = {v: {} for v in tags}
            reports = {v: {} for v in tags}
            for k, owner in bank.matrices.items():
                if owner != z:
                    continue
                name = (
                    bank.entries[k]["name"]
                    .removeprefix("graph.model.")
                    .removesuffix(".weight")
                )
                fitdata, holdout = stats.pop((name, 0)), stats.pop((name, 1))
                results = adapt(bank, components, k, fitdata, holdout, depth, tags)
                for v, (new, info) in results.items():
                    values[v].update(new)
                    reports[v][name] = info
            for v in tags:
                recipe = {
                    "student": key,
                    "parent": arch[z],
                    "teacher": "w8",
                    "images": manifest["image_digest"],
                    "n": manifest["per_domain"],
                    "seed": manifest["seed"],
                    "option": v,
                    "residual": list(OPTIONS[v]),
                    "split": [3, 1],
                }
                bank.save(targets[v][z], depth, values[v], recipe, reports[v], [z])
            print("fitted", z, tags, flush=True)
    return ["_".join((arch | new).values()) for new in targets.values()]


@torch.inference_mode()
def main(keys, job, methods, regions, n, seed):
    if (study("s16") / "locked.json").is_file():
        raise ValueError("Frozen")
    session = Session("s16")
    items, manifest = inputs_manifest(n, seed)
    _, teacher = network(source("s16"))
    tests = []
    for i, key in enumerate(keys):
        tests.extend(
            fit(
                session.bank,
                items,
                manifest,
                teacher,
                key,
                job + str(i),
                methods,
                regions,
            )
        )
    session.run(tests, cache=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--methods", default="bdgrm")
    p.add_argument(
        "--regions", nargs="+", default=["backbone", "neck", "detect", "pose"]
    )
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=SEED + 2)
    a = p.parse_args()
    main(a.keys, a.job, a.methods, a.regions, a.n, a.seed)
