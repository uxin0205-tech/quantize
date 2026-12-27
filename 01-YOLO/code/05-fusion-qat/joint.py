"""Joint four-bit LSQ fine-tuning of a complete neck on an integer-exact forward path.

Shadow variables and the surrogate derivative are training-only. All exported parameters
use the existing payload format. The activation steps and head format are unchanged.
"""

import math
import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from adaptive.grids import encode
from adaptive.m04_trace import effective
from bitstorage import decode_groups
from final06.method_sweep import change
from final06.protocol import BASE, read, sha, write
from integer_ops import ONE, fixed, matmul, recode, rshift, signed_div
from region_fit import int_scale
from s16_integer import S16, hadamard, xnor

from .neck import CACHE, bank_at, fusion, model
from .plan import EPOCHS, HOLDOUT, PARENT, TRAIN, YOLO, name

RATE_W = 0.003
RATE_S = 0.00075
LIMIT = math.log(1.25)
WMIN, WMAX = -8, 7


def through(hard, tangent):
    return hard.float() + (tangent - tangent.detach())


def values(data):
    return torch.from_numpy(np.ascontiguousarray(data)).cuda()


class Uniform:
    """Signed W4 groups. Retain the exactly rounded multiplier for the forward call."""

    def __init__(self, key, bank, operator, teacher, arm):
        self.key = key
        self.shape = tuple(bank.entries[key]["shape"])
        self.q0 = operator.q.clone()
        self.m0 = operator.mul.clone()
        self.shift = operator.frac - 4
        a = self.m0.float().view(-1, 1)
        self.step = torch.where(a < 0, -a / 16, a) * 2.0 ** (-self.shift)
        self.scale = torch.nn.Parameter(
            torch.zeros_like(self.step), requires_grad=arm != "weight"
        )
        # Keep fractional information from the W8 parent inside each LSQ4 cell.
        raw = decode_groups(teacher[key], math.prod(self.shape))
        src, frac = fixed(raw, self.shape)
        offset = (
            values(src).reshape_as(self.q0).float() * 2.0 ** (-frac) / self.step
            - self.q0
        )
        latent = self.q0.float() + offset.clamp(-0.49, 0.49)
        self.latent = torch.nn.Parameter(latent, requires_grad=arm != "scale")
        self.width = self.q0.shape[-1]
        self.factor = 1 / math.sqrt(self.width * WMAX)
        self.op = operator

    def weights(self):
        factor = self.scale.exp()
        m, step = int_scale(self.step * factor.detach(), self.shift)
        # Scale gradient only. The code and scale actually used in the forward pass
        # lie on the hardware lattice even when an optimizer step is sub-LSB.
        ratio = through(step / self.step, factor * self.factor)
        u = self.latent / ratio
        grid = u.detach().round().clamp(WMIN, WMAX)
        mask = (u.detach() > WMIN) & (u.detach() < WMAX)
        q = through(grid, u * mask)
        self.op.q = grid.to(torch.int8).contiguous()
        self.op.mul = m.reshape_as(self.m0).contiguous()
        return (q * ratio * self.step).view(self.shape)

    @torch.no_grad()
    def encoded(self):
        self.weights()
        fields = encode(
            self.op.q, self.op.mul, self.shift, self.op.q.reshape(self.shape), 4
        )
        check = decode_groups(fields, math.prod(self.shape))
        if not np.array_equal(
            check["grid"], self.op.q.cpu().numpy()
        ) or not np.array_equal(check["mult"], self.op.mul.cpu().numpy()):
            raise ArithmeticError("Round-trip code mismatch")
        return fields


class Graph(S16):
    def __init__(self, base, bank, arm):
        self.layers = base.layers
        self.used = set()
        self.tables = base.tables
        self.spline = base.spline
        self.parts = {}
        self.check_magnitude = torch.zeros((), device="cuda", dtype=torch.int64)
        teacher = bank.components(BASE)
        for k, z in bank.matrices.items():
            if z != "neck":
                continue
            n = (
                bank.entries[k]["name"]
                .removeprefix("graph.model.")
                .removesuffix(".weight")
            )
            self.parts[n] = Uniform(k, bank, self.layers[n], teacher, arm)
        if (
            len(self.parts) != 42
            or sum(v.q0.numel() for v in self.parts.values()) != 7416064
        ):
            raise ValueError("Unexpected 06 fusion set")

    def silu(self, x):
        raw = S16.silu(self, x.detach().int())
        surrogate = F.silu(x / ONE) * ONE
        return through(raw, surrogate)

    def linear(self, name, x):
        p = self.parts[name]
        self.used.add(name)
        w = p.weights()
        raw = x.detach().int()
        a, step = recode(raw, p.op.g)
        hard = p.op.codes(a, step)
        self.check_magnitude = torch.maximum(
            self.check_magnitude, hard.abs().amax().long()
        )
        if not torch.is_grad_enabled():
            return hard.float()
        restored = through(effective(a, step, p.op.g), x)
        y = F.conv2d(
            restored.permute(0, 3, 1, 2),
            w,
            stride=p.op.stride,
            padding=p.op.padding,
            groups=p.op.c if p.op.depth else 1,
        )
        return through(hard, y.permute(0, 2, 3, 1))

    def attention(self, name, x):
        b, h, w, _ = x.shape
        n = h * w

        def project(key):
            return (
                self.cv(name + ".qkv." + key, x, False)
                .reshape(b, n, 4, -1)
                .transpose(1, 2)
            )

        q, k, v = (project(s) for s in ("q", "k", "v"))
        prefix = name + ".score.affine.cached_"
        scale = self.tables[prefix + "scale_codes"]
        qi, ki, vi = q.detach().int(), k.detach().int(), v.detach().int()
        score = xnor(qi, ki) * scale[None, :, 0, None, None]
        score += xnor(hadamard(qi), hadamard(ki)) * scale[None, :, 1, None, None]
        z = torch.arange(n, device=x.device)
        for axis, coord in (("x", z % w), ("y", z // w)):
            diff = coord[:, None] - coord[None, :] + 31
            score += self.tables[prefix + "bias_" + axis][:, diff]
        u = rshift(score - score.amax(-1, keepdim=True), 2).clamp(-2560, 0) + 2560
        lut = self.tables[name + ".normalizer.exp.endpoint_table"]
        j = (u >> 7).clamp_max(19)
        lo = lut[j]
        weights = lo + (((lut[j + 1] - lo) * (u - (j << 7))) >> 7)
        mix = signed_div(matmul(weights, vi), weights.sum(-1, keepdim=True)).int()
        if torch.is_grad_enabled():

            def sign(a):
                normalized = a / a.detach().abs().mean(-1, keepdim=True).clamp_min(1)
                return through(
                    (a.detach() >= 0).float() * 2 - 1, normalized.clamp(-1, 1)
                )

            def dots(l, r, head):
                return (sign(l) @ sign(r).transpose(-2, -1)) * scale[
                    None, :, head, None, None
                ].float()

            approx = dots(q, k, 0) + dots(hadamard(q), hadamard(k), 1)
            prob = (through(score, approx) / 4096).softmax(-1)
            exact = weights.float() / weights.sum(-1, keepdim=True)
            mix = through(mix, through(exact, prob) @ v)
        else:
            mix = mix.float()
        pos = self.cv(name + ".pe", v.transpose(1, 2).reshape_as(x), False)
        return self.cv(name + ".proj", mix.transpose(1, 2).reshape_as(x) + pos, False)


def features(row):
    path = CACHE / row["file"]
    if sha(path) != row["sha256"]:
        raise ValueError(path)
    with np.load(path, allow_pickle=False) as a:
        return {k: torch.from_numpy(a[k]) for k in a.files}


def batch(d):
    return [
        tuple(d[tag + str(i)].cuda().float() for i in range(3))
        for tag in ("x", "y", "l")
    ]


def objective(outputs, truth, logits):
    losses = []
    for estimate, target, score in zip(outputs, truth, logits, strict=True):
        # Each spatial mask has mean one. A circular shift preserves all its values.
        prob = (score / ONE).sigmoid().square()
        mass = prob.mean((1, 2), keepdim=True)
        mask = 0.5 + 0.5 * (prob + 1e-6) / (mass + 1e-6)
        roll = mask.roll((mask.shape[1] // 2, mask.shape[2] // 2), (1, 2))
        error = ((estimate - target) / ONE).square().mean(-1)
        norm = (target / ONE).square().mean((1, 2, 3), keepdim=False).clamp_min(1e-8)
        losses.append(
            torch.stack([(error * w).mean((1, 2)) / norm for w in (1, mask, roll)], 1)
        )
    return torch.stack(losses).mean(0)


def difference(g):
    return {
        k: {
            "codes": int((v.op.q != v.q0).sum()),
            "multipliers": int((v.op.mul != v.m0).sum()),
        }
        for k, v in g.parts.items()
    }


@torch.no_grad()
def evaluate(g, checks):
    parts = []
    for item in checks:
        x, y, score = batch(item)
        parts.append(objective(fusion(g, x), y, score))
    result = torch.cat(parts)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Nonfinite check")
    return result.cpu().numpy()


def check_forward(g, base, sample, initial=False):
    with torch.no_grad():
        x, _, _ = batch(sample)
        actual = fusion(g, x)
        reference = base.trunk(sample["rgb"].cuda())
        for i, (a, r) in enumerate(zip(actual, reference, strict=True)):
            if not torch.equal(a, r.float()) or (
                initial and not torch.equal(r.cpu(), sample["p" + str(i)].int())
            ):
                raise ArithmeticError(
                    ("Forward mismatch", i, float((a - r).abs().max()))
                )
        if g.used != set(g.parts) or g.check_magnitude.item() >= 2**24:
            raise ValueError("Incomplete or inexact fusion inputs")
        if initial and any(
            k["codes"] or k["multipliers"] for k in difference(g).values()
        ):
            raise ValueError("Changed initial weights")


def recipe(arm, seed):
    return {
        "arm": arm,
        "seed": seed,
        "cache": sha(CACHE / "index.json"),
        "protocol": sha(YOLO.parent / "protocol.json"),
        "script": sha(Path(__file__)),
        "loader": sha(Path(__file__).with_name("neck.py")),
        "epochs": EPOCHS,
        "lr_weight": RATE_W,
        "lr_scale": RATE_S,
        "s_limit": LIMIT,
        "parent": PARENT,
        "feature_masks": [0.5, 0.5],
        "wmin": WMIN,
        "wmax": WMAX,
    }


def fit(arm, seed, pilot=False):
    tag = name(arm, seed)
    index = read(CACHE / "index.json")
    bank = bank_at()
    base, h = model(bank, PARENT)
    if h != index["parent"]:
        raise ValueError("Wrong parent bank")
    g = Graph(base, bank, arm)
    if not pilot and (YOLO / "fits" / (tag + ".json")).exists():
        rec = read(YOLO / "fits" / (tag + ".json"))
        if (
            rec["recipe"] != recipe(arm, seed)
            or rec["bank"] != bank.info(tag)["sha256"]
        ):
            raise ValueError("Different run")
        return
    samples = index["samples"]
    n = 16 if pilot else None
    if [sum(z["count"] for z in samples[k]) for k in ("train", "check")] != [
        TRAIN,
        HOLDOUT,
    ]:
        raise ValueError("Different sample counts")
    allnames = [v for k in ("train", "check") for a in samples[k] for v in a["images"]]
    if len(set(allnames)) != TRAIN + HOLDOUT:
        raise ValueError("Data split leak")
    train = [features(j) for j in samples["train"][:n]]
    checks = [features(j) for j in samples["check"][:n]]
    for sample in (train[0], checks[0]):
        check_forward(g, base, sample, True)
    groups = []
    if arm != "scale":
        groups.append({"params": [v.latent for v in g.parts.values()], "lr": RATE_W})
    if arm != "weight":
        groups.append({"params": [v.scale for v in g.parts.values()], "lr": RATE_S})
    opt = torch.optim.Adam(groups, eps=1e-12, foreach=False)
    params = list(chain.from_iterable(group["params"] for group in groups))
    rng = torch.Generator().manual_seed(seed)
    curves = [evaluate(g, checks)]
    steps = 0
    start = time.monotonic()
    print("initial", tag, curves[0].mean(0).tolist(), "n", len(train), flush=True)
    for epoch in range(3 if pilot else EPOCHS):
        losses = []
        for j in torch.randperm(len(train), generator=rng).tolist():
            inputs, ref, logits = batch(train[j])
            opt.zero_grad(set_to_none=True)
            result = fusion(g, inputs)
            loss = objective(result, ref, logits).mean(0)[
                {"person": 1, "roll": 2}.get(arm, 0)
            ]
            loss.backward()
            if steps == 0:
                missing = [
                    k
                    for k, v in g.parts.items()
                    if any(
                        p.requires_grad
                        and (p.grad is None or not p.grad.count_nonzero())
                        for p in (v.latent, v.scale)
                    )
                ]
                if missing:
                    raise ArithmeticError(("Missing gradient", missing))
            torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for v in g.parts.values():
                    v.scale.clamp_(-LIMIT, LIMIT)
                    v.latent.clamp_(-10, 9)
            losses.append(loss.detach())
            steps += 1
        hold = evaluate(g, checks)
        curves.append(hold)
        print(
            "epoch",
            epoch + 1,
            "steps",
            steps,
            "train",
            float(torch.stack(losses).mean()),
            "check",
            hold.mean(0).tolist(),
            "elapsed",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    for sample in (train[0], checks[0]):
        check_forward(g, base, sample)
    before = bank.components(PARENT)
    parts = {k: v for k, v in before.items() if bank.owners.get(k) == "neck"}
    for item in g.parts.values():
        parts[item.key] = item.encoded()
    changed = difference(g)
    nc = sum(v["codes"] for v in changed.values())
    nm = sum(v["multipliers"] for v in changed.values())
    if not nc or (arm != "weight" and nm == 0) or (arm == "weight" and nm):
        raise ValueError(("No effective update", nc, nm))
    metrics = {
        "changed_codes": nc,
        "changed_multipliers": nm,
        "per_layer": changed,
        "steps": steps,
        "holdout": np.stack(curves).mean(1).tolist(),
        "max_abs_q11": int(g.check_magnitude),
    }
    print("changed", nc, nm, "forward+encoding OK", flush=True)
    if pilot:
        return metrics
    key = change(PARENT, 1, tag)
    if not (bank.store / tag).exists():
        bank.save(tag, 4, parts, recipe(arm, seed), metrics, regions=["neck"])
    if bank.info(tag)["recipe"] != recipe(arm, seed):
        raise ValueError("Mismatched integer export")
    after = bank.components(key)
    active = {obj.key for obj in g.parts.values()}
    if after.keys() != before.keys():
        raise ValueError("Parameter set")
    for k, fields in after.items():
        expected = parts[k] if k in active else before[k]
        if expected.keys() != fields.keys() or any(
            not np.array_equal(a, expected[n]) for n, a in fields.items()
        ):
            raise ValueError(("Unexpected field changes", k))
    replay, _ = model(bank, key)
    for sample in (train[0], checks[0]):
        check_forward(g, replay, sample)
    from final06.system_pose import save

    dest = YOLO / "fits"
    save(dest / (tag + ".npz"), {"checks": np.stack(curves)})
    write(
        dest / (tag + ".json"),
        {
            "id": tag,
            "key": key,
            "recipe": recipe(arm, seed),
            "bank": bank.info(tag)["sha256"],
            "steps": steps,
            "checks": sha(dest / (tag + ".npz")),
            "metrics": metrics,
        },
    )


def package(arm, seed):
    from final06.method_package import export_model

    bank = bank_at()
    tag = name(arm, seed)
    rec = read(YOLO / "fits" / (tag + ".json"))
    if rec["recipe"] != recipe(arm, seed) or rec["bank"] != bank.info(tag)["sha256"]:
        raise ValueError("Insufficient evidence")
    folder = YOLO / "models" / tag
    export_model(tag, "s16", rec["key"], bank, folder)


def tune():
    # Short development only. No complete COCO or OCHuman scores are available to this procedure.
    global RATE_W, RATE_S
    rates = [(0.0006, 0.00015), (0.0015, 0.0004), (0.003, 0.00075), (0.006, 0.001)]
    values = []
    for RATE_W, RATE_S in rates:
        torch.manual_seed(1227)
        print("rates", RATE_W, RATE_S, flush=True)
        try:
            m = fit("joint", 1221, True)
        except ValueError as exc:
            if "No effective update" not in str(exc):
                raise
            values.append({"lr": [RATE_W, RATE_S], "no_effect": str(exc)})
            continue
        values.append(
            {
                "lr": [RATE_W, RATE_S],
                "curve": m["holdout"],
                "codes": m["changed_codes"],
                "scales": m["changed_multipliers"],
            }
        )
    write(
        YOLO / "pilot.json",
        {
            "trials": values,
            "metric": "unweighted relative feature MSE at 48 updates",
            "fit_batches": 16,
            "check_batches": 16,
        },
    )
