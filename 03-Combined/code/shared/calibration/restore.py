"""Calibrate the output convolutions against an actual integer W8 teacher."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from infer import network
from integer_ops import ONE, recode
from region_layout import source
from weight_grid import encode_adaptive

from .data import SEED, batches_for, inputs_manifest, study
from .dev import Session
from .feedback import refine
from .grids import decode, encode
from .storage import policy

# view, fraction of teacher residual, bias only, classifier only
OPTIONS = {
    "b": ("focus", 0.7, True, False),
    "u": ("all", 0.7, False, False),
    "c": ("focus", 0.7, False, True),
    "f": ("focus", 0.7, False, False),
    "s": ("focus", 1.0, False, False),
    "h": ("focus", 0.18, False, False),
    "j": ("focus", 0.35, False, False),
    "k": ("both", 0.18, False, False),
    "l": ("both", 0.35, False, False),
    "r": ("both", 0.7, False, False),
    "t": ("both", 0.35, False, True),
}


def layers():
    for task in ("pose", "detect"):
        for i in range(3):
            prefix = f"23.{task}_head.one2one_cv"
            cls = f"{prefix}3.{i}.2"
            yield task, cls, cls, "cls"
            yield task, f"{prefix}2.{i}.2", cls, "box"
            if task == "pose":
                yield task, f"{prefix}4_kpts.{i}", cls, "kpt"


class Capture:
    def __init__(self, net, student):
        self.net = net
        self.data = {}
        self.student = student
        self.scores = {}
        self.which = {k for _, k, _, _ in layers()}
        self.fn = net.linear
        net.linear = self.call

    def call(self, name, x):
        if name not in self.which:
            return self.fn(name, x)
        if not self.student:
            result = self.fn(name, x)
            self.data[name] = result
            return result
        self.net.used.add(name)
        op = self.net.layers[name]
        a, step = recode(x, op.g)
        self.data[name] = (
            a.view(*step.shape, op.g).int() * step[..., None].int()
        ).view_as(x)
        y = op.codes(a, step)
        if ".one2one_cv3." in name:
            self.scores[name] = y
        return y

    def __call__(self, x, tasks):
        self.data.clear()
        self.scores.clear()
        self.net(x, tasks=tasks)
        return self.data

    def close(self):
        self.net.linear = self.fn
        self.data.clear()
        self.scores.clear()


class Moments:
    def __init__(self):
        self.data = {}

    def add(self, key, x, y, weight):
        z = torch.cat((x, y), dim=1)
        aug = torch.nn.functional.pad(z, (0, 1), value=1)
        mat = aug.T @ (aug * weight.view(-1, 1))
        if key not in self.data:
            self.data[key] = torch.zeros_like(mat, dtype=torch.float64)
        self.data[key] += mat

    def resolve(self, key, c):
        mat = self.data[key]
        mat = (mat + mat.T) / (2 * mat[-1, -1])
        mu = mat[-1, :-1]
        cov = mat[:-1, :-1] - torch.outer(mu, mu)
        return tuple(
            v.float().contiguous()
            for v in [mu[:c], mu[c:], cov[:c, :c], cov[c:, :c], cov[c:, c:]]
        )


def gather(teacher, student, items, views):
    stats = Moments()
    for domain, images in items.items():
        tasks = ("detect", "pose") if domain == "person" else ("pose",)
        for pixels, _, _ in batches_for(domain, images):
            ref = teacher(pixels, tasks)
            inp = student(pixels, tasks)
            for task, name, cls, kind in layers():
                if task not in tasks:
                    continue
                x = inp[name]
                y = ref[name]
                n, h, w, c = x.shape
                k = y.size(-1)
                x = x.reshape(-1, c).float() / ONE
                y = y.reshape(-1, k).float() / ONE
                if kind == "kpt":
                    mag = ref[cls][..., 1]
                else:
                    mag = ref[cls].amax(-1)
                prob = (mag.float() / ONE).sigmoid().view(n, -1)
                weight = prob.sqrt() if kind == "cls" else prob
                # Give each image equal mass. The constant prevents empty images
                # from assigning all weight to numerical noise.
                weight = (weight + 1e-5) / (weight.mean(1, keepdim=True) + 1e-5)
                mix = 0.7 if kind == "cls" else 0.93
                focus = 1 - mix + mix * weight
                if "focus" in views:
                    stats.add(("focus", name), x, y, focus / (h * w))
                if "all" in views:
                    stats.add(("all", name), x, y, torch.full_like(weight, 1 / (h * w)))
                if "both" in views:
                    top = torch.maximum(ref[cls], student.scores[cls])
                    if task == "detect":
                        peak = top[..., 0]
                    elif kind == "kpt":
                        peak = top[..., 1]
                    else:
                        peak = top.amax(-1)
                    # The union also covers locations where only the student fires.
                    pr = (peak.float() / ONE).sigmoid().reshape(n, -1)
                    norm = (pr + 1.0e-6) / (pr.mean(1, keepdim=True) + 1.0e-6)
                    stats.add(("both", name), x, y, (0.05 + 0.95 * norm) / (h * w))
        print("paired", domain, len(images), flush=True)
    return stats


def bias_of(bank, parts, name):
    key = bank.names[name]
    fields = parts[key]
    if "grid" in fields or "codec" in fields:
        shape = bank.entries[key]["shape"]
        q, s, _ = decode(fields, torch.empty(shape, device="cuda"))
        b = (q * s).reshape(-1)
    elif "fixed" in fields:
        b = torch.from_numpy(fields["fixed"]).cuda().float().flatten() * 2.0 ** -int(
            fields["shift"].item()
        )
    else:
        raise ValueError((name, fields.keys()))
    return key, b


def solve(w, bias, q0, s0, shift, moment, bits, table, tr, bias_only):
    mu, target, H, C, Y = moment
    W = w.flatten(1)
    residual = target - bias - W @ mu
    delta = C - W @ H
    reg = H.clone()
    diag = reg.diagonal()
    diag.add_(diag * 0.03 + diag.mean().clamp_min(1e-8) * 0.02)
    if bias_only:
        result = None
        after = W
        info = {"changed": 0, "changed_steps": 0}
    else:
        q, m, s, exp, info = refine(
            w,
            q0,
            s0,
            shift,
            reg[None],
            bits,
            table,
            sweeps=4,
            inner=24,
            extra=tr * delta[None],
        )
        result = encode(q, m, exp, w, bits, table)
        after = (q * s).view_as(W)
    b = bias + tr * residual + (W - after) @ mu

    def error(weight, intercept):
        y = target - intercept - weight @ mu
        return float(
            (Y.diagonal() + (weight * (weight @ H - 2 * C)).sum(-1) + y.square()).sum()
        )

    info.update(residual_before=error(W, bias), residual_target=error(after, b))
    return result, b, info


def fit(bank, items, manifest, teacher, key, job, options):
    root = study("s16")
    cfg = policy("s16", key)
    parts = bank.components(key)
    out = {v: {z: f"{job}{v}{z[0]}" for z in ("detect", "pose")} for v in options}
    missing = {
        v: [z for z, m in group.items() if not (bank.store / m).exists()]
        for v, group in out.items()
    }
    for v, group in out.items():
        for z, m in group.items():
            if z not in missing[v]:
                spec = bank.info(m)
                rec = spec["recipe"]
                if (rec["student"], rec["images"], rec["option"], spec["regions"]) != (
                    key,
                    manifest["image_digest"],
                    v,
                    [z],
                ):
                    raise ValueError("Mismatched restoration checkpoint")
    if any(missing.values()):
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "student"
            bank.export(key, path)
            _, net = network(path)
            student = Capture(net, True)
            try:
                moments = gather(
                    teacher, student, items, {OPTIONS[v][0] for v in options}
                )
            finally:
                student.close()
        for v, regions in missing.items():
            view, trust, bias_only, cls_only = OPTIONS[v]
            for z in regions:
                parent = cfg[z]
                depth = bank.info(parent)["bits"]
                owned = {k: parts[k] for k, r in bank.owners.items() if r == z}
                diagnostics = {}
                for task, layer, _, kind in layers():
                    if task != z or (cls_only and kind != "cls"):
                        continue
                    name = "graph.model." + layer
                    k = bank.names[name + ".weight"]
                    shape = bank.entries[k]["shape"]
                    q0, s0, shift = decode(parts[k], torch.empty(shape, device="cuda"))
                    w = (q0 * s0).reshape(shape)
                    bname = name + ".bias"
                    bk, b = bias_of(bank, parts, bname)
                    table = parts[k].get("alphabet")
                    vals = moments.resolve((view, layer), shape[1])
                    fields, b, info = solve(
                        w, b, q0, s0, shift, vals, depth, table, trust, bias_only
                    )
                    if fields is not None:
                        owned[k] = fields
                    packed, _ = encode_adaptive(b, bname, "s16", permit_tail=False)
                    owned[bk] = {x: y for x, y in packed.items() if x != "tail"}
                    diagnostics[name] = info
                recipe = {
                    "images": manifest["image_digest"],
                    "seed": manifest["seed"],
                    "n": manifest["per_domain"],
                    "teacher": "w8",
                    "student": key,
                    "parent": parent,
                    "option": v,
                    "view": view,
                    "fraction": trust,
                    "bias_only": bias_only,
                    "cls_only": cls_only,
                }
                bank.save(out[v][z], depth, owned, recipe, diagnostics, [z])
                print(
                    "calibrated",
                    key,
                    out[v][z],
                    sum(d["changed"] for d in diagnostics.values()),
                    flush=True,
                )
    return [
        "_".join([cfg["backbone"], cfg["neck"], group["detect"], group["pose"]])
        for group in out.values()
    ]


@torch.inference_mode()
def main(keys, job, options, n, seed):
    session = Session("s16")
    if (study("s16") / "locked.json").exists():
        raise ValueError("Locked")
    items, manifest = inputs_manifest(n, seed)
    _, base = network(source("s16"))
    teacher = Capture(base, False)
    cases = []
    try:
        for i, key in enumerate(keys):
            cases += fit(
                session.bank, items, manifest, teacher, key, f"{job}{i}", options
            )
    finally:
        teacher.close()
    session.run(sorted(cases), cache=True)
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="bucfs")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=SEED + 1)
    a = p.parse_args()
    main(a.keys, a.job, a.options, a.n, a.seed)
