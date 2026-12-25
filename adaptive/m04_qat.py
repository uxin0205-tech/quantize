"""Fit existing group multipliers in M04 from RGB to the frozen W8 pose reader."""

import argparse
import math

import torch
import torch.nn.functional as F

from integer_ops import recode, signed_div
from m04_integer import BB, U
from region_fit import int_scale
from region_layout import REGIONS

from .m04_block import Adjust, Pair, const
from .m04_data import TAG, fit_crops, prepare, receipt
from .m04_local import indices, loss, ste, teacher
from .m04_readout import load
from .m04_scan_fit import Scan, grid
from .m04_trace import effective
from .storage import Bank

# objectives and choice of full or truncated backward recurrence
OPTIONS = {
    "v": (0.0, False, True),
    "p": (0.0, False, True),  # More people with the original step budget
    "m": (1.0, True, True),
    "r": (0.0, False, False),
    "d": (1.0, False, True),
}
ZONES = REGIONS[TAG][:3]
LIMIT = 0.25
LR = 0.003


class Student:
    def __init__(self, bank, net, key, temporal):
        self.net = net
        self.bank = bank
        self.teacher_site = Adjust(net, bank, key, False)
        self.paths = {
            site: Scan(net, site, "j" if temporal else "l") for site in net.scans
        }
        self.fields = bank.components(key)
        self.parts = {}
        self.params = []
        self.params.extend(self.teacher_site.off.values())
        for scan in self.paths.values():
            self.params.extend(scan.offset.values())
        for k, zone in bank.matrices.items():
            name = bank.entries[k]["name"].removesuffix(".weight")
            if zone == "backbone" or (
                zone == "ss2d"
                and name.endswith((".conv2d", ".in_proj", ".phase_mixer"))
            ):
                layer = net.layers[name]
                base = grid(layer)
                offset = torch.nn.Parameter(torch.zeros_like(base))
                self.parts[name] = (k, layer, base, offset)
                self.params.append(offset)
        if len(self.parts) != 26 or len(self.params) != 26 + 15 + sum(
            len(z.offset) for z in self.paths.values()
        ):
            raise ValueError("Incomplete gradients")
        self.weights = {}

    def install(self):
        self.weights = {}
        for name, (k, layer, s, offset) in self.parts.items():
            target = s * (1 + offset)
            m, step = int_scale(target.detach(), layer.shift - 4)
            layer.mul.copy_(m.view_as(layer.mul))
            if torch.is_grad_enabled():
                theta = layer.q.float() * (step + (target - target.detach()))
                shape = self.bank.entries[k]["shape"]
                self.weights[name] = theta.reshape(shape)
                if name.endswith(".phase_mixer"):
                    self.paths[name.removesuffix(".phase_mixer")].phase = self.weights[
                        name
                    ]

    def affine(self, name, x):
        layer = self.net.layers[name]
        q, s = recode(x.raw, layer.g)
        hard = layer.codes(q, s)
        if not torch.is_grad_enabled():
            return const(hard)
        value = ste(effective(q, s, layer.g), x.grad)
        w = self.weights[name]
        if w.ndim == 4:
            pred = F.conv2d(
                value.permute(0, 3, 1, 2),
                w,
                stride=layer.stride,
                padding=layer.padding,
                groups=layer.c if layer.depth else 1,
            ).permute(0, 2, 3, 1)
        else:
            pred = F.linear(value, w)
        return Pair(hard, ste(hard, pred))

    def act(self, name, x):
        return Pair(*self.teacher_site.read.activate(x.raw, x.grad, name, 2048))

    def backbone(self, rgb, check):
        norm = self.teacher_site.norm
        self.install()
        x = const(
            signed_div(
                ((rgb.permute(0, 2, 3, 1).int() << 8) - self.net.mean) * U, self.net.std
            )
        )
        p = BB + "patch_embed."
        x = norm(p + "2", self.affine(p + "0", x))
        x = norm(p + "7", self.affine(p + "5", self.act(p + "4", x)))
        for i, depth in enumerate((1, 1, 2, 1)):
            prefix = BB + f"layers.{i}."
            for j in range(depth):
                site = prefix + f"blocks.{j}."
                z = norm(site + "norm", x)
                if i:
                    k = site + "op"
                    layer = self.paths[k]
                    layer.install()
                    h = self.act(
                        k + ".act",
                        self.affine(k + ".conv2d", self.affine(k + ".in_proj", z)),
                    )
                    update = layer.process(z.raw, h.raw, check, h.grad)
                else:
                    update = self.affine(site + "op.deploy", z)
                x = x + update
                z = self.affine(site + "mlp.fc1", norm(site + "norm2", x))
                x = x + self.affine(site + "mlp.fc2", self.act(site + "mlp.act", z))
            if i == 3:
                break
            p = prefix + "downsample."
            if i < 2:
                x = self.affine(p + "1", x)
            else:
                x = self.affine(p + "1.1", self.affine(p + "1.0", x))
            x = norm(p + "3", x)
        return norm(BB + "outnorm3", x)

    def forward(self, rgb, check=False, with_context=False):
        features = self.backbone(rgb, check)
        block = self.teacher_site
        tokens, memory = block.forward(features)
        out = block.read.trace(tokens, memory)
        if check:
            with torch.no_grad():
                actual = self.net.backbone(rgb)
                joints, mem = self.net.transformer(actual)
                truth = block.read.compare(joints, mem)
                if not all(
                    torch.equal(a, b)
                    for a, b in [
                        (features.raw, actual),
                        (tokens.raw, joints),
                        (memory.raw, mem),
                        *zip(truth[:3], out, strict=True),
                    ]
                ):
                    raise ValueError("Training path differs from the integer graph")
        if with_context:
            return out, features.grad, memory.grad
        return out

    @torch.no_grad()
    def save(self, key, methods, recipe, detail, images):
        self.forward(images, True)
        reference = self.net(images)
        if int(self.net.counts[:, 0].sum()):
            raise ValueError("SS2D saturation")
        updated = self.fields.copy()
        tf, _, _ = self.teacher_site.values()
        updated.update(tf)
        for scan in self.paths.values():
            scan.capture(self.bank, updated)
        for k, layer, _, _ in self.parts.values():
            updated[k] = dict(updated[k], mult=layer.mul.flatten().cpu().numpy().copy())
        total = 0
        for zone, parent, method in zip(
            ZONES, key.split("_")[:3], methods, strict=True
        ):
            payload = {
                k: v for k, v in updated.items() if self.bank.owners.get(k) == zone
            }
            matrix = [k for k in payload if k in self.bank.matrices]
            n = sum(
                int((updated[k]["mult"] != self.fields[k]["mult"]).sum())
                for k in matrix
            )
            count = sum(updated[k]["mult"].size for k in matrix)
            total += len(matrix)
            for k, new in payload.items():
                old = self.fields[k]
                if old.keys() != new.keys() or any(
                    old[v].tobytes() != new[v].tobytes()
                    for v in old
                    if v != "mult" or k not in matrix
                ):
                    raise ValueError("Unplanned weight or bias change")
            metadata = {**recipe, "parent": parent, "zone": zone}
            report = {**detail, "changed": n, "eligible": count}
            if (self.bank.store / method).exists():
                if metadata != self.bank.info(method)["recipe"]:
                    raise ValueError("Recipe mismatch")
            else:
                self.bank.save(
                    method,
                    self.bank.info(parent)["bits"],
                    payload,
                    metadata,
                    report,
                    regions=[zone],
                )
        if total != 53:
            raise ValueError("Expected all 53 upstream matrices")
        child = "_".join([*methods, "w8"])
        archived = load(self.bank, child)(images)
        if not all(torch.equal(archived[k], v) for k, v in reference.items()):
            raise ValueError("Stored QAT output disagrees with validation")
        return child


def optimize(
    bank, key, prefix, opt, epochs, pixels, reference, info, batch, auxiliary=None
):
    strength, focus, temporal = OPTIONS[opt]
    tags = [prefix + opt + sig for sig in "bst"]
    args = {
        "student": key,
        "teacher": bank.hashes["w8"],
        "seed": info["seed"],
        "input": info["input_sha256"],
        "groups": tags,
        "mode": opt,
        "objective": list(OPTIONS[opt]),
        "lr": LR,
        "limit": LIMIT,
        "epochs": epochs,
        "batch": batch,
    }
    if auxiliary is not None:
        args["auxiliary"] = auxiliary.config
    if all((bank.store / m).exists() for m in tags):
        if any(
            any(bank.info(m)["recipe"].get(k) != v for k, v in args.items())
            for m in tags
        ):
            raise ValueError("Training recipe changed")
        return "_".join([*tags, "w8"])
    model = Student(bank, load(bank, key), key, temporal)
    gen = torch.Generator(device="cuda").manual_seed(info["seed"])
    optimizer = torch.optim.Adam(model.params, lr=LR, eps=1.0e-10, foreach=False)
    if len(pixels) > 2048:
        from region_layout import read

        base = read(bank.root / f"fit_{info['seed']}_2048_plain.json")
        if (
            info["ids"][:2048] != base["ids"]
            or info["image_ids"][:2048] != base["image_ids"]
        ):
            raise ValueError("Unexpected prefix in larger fit partition")
        initial, valid = indices(base)
        held = {base["image_ids"][k] for k in valid.tolist()}
        train = torch.tensor(
            [i for i, img in enumerate(info["image_ids"]) if img not in held],
            device="cuda",
        )
        if not torch.equal(train[: len(initial)], initial):
            raise ValueError("Different samples on shared split")
        samples = len(initial) if opt == "p" else len(train)
    else:
        if opt == "p":
            raise ValueError("Paired steps require a larger pool")
        train, valid = indices(info)
        samples = len(train)
    seen = set()
    curve = []
    best = math.inf
    for epoch in range(epochs + 1):
        if epoch:
            order = train[torch.randperm(len(train), device="cuda", generator=gen)][
                :samples
            ]
            seen.update(order.tolist())
            optimizer.param_groups[0]["lr"] = LR * (1 - 0.85 * (epoch - 1) / epochs)
            for j, idx in enumerate(order.split(batch)):
                optimizer.zero_grad(set_to_none=True)
                y = model.forward(
                    pixels[idx],
                    check=j == 0 and epoch == 1,
                    with_context=auxiliary is not None,
                )
                if auxiliary is not None:
                    y, features, memory = y
                objective, _ = loss(y, reference, idx, strength, focus)
                if auxiliary is not None:
                    objective = objective + auxiliary(features, memory, idx)
                objective.backward()
                if j == 0 and any(v.grad is None for v in model.params):
                    raise ValueError("Disconnected projection")
                torch.nn.utils.clip_grad_norm_(
                    model.params, 1.0, error_if_nonfinite=True, foreach=False
                )
                optimizer.step()
                with torch.no_grad():
                    for v in model.params:
                        v.clamp_(-LIMIT, LIMIT)
        with torch.no_grad():
            scores = []
            for j, idx in enumerate(valid.split(batch)):
                y = model.forward(pixels[idx], check=(j == 0 and epoch in (0, epochs)))
                scores.append(
                    torch.stack(loss(y, reference, idx, strength, focus)) * len(idx)
                )
            value, rate = (torch.stack(scores).sum(0) / len(valid)).tolist()
            if (
                not 0 <= value < 1e5
                or not 0 <= rate <= 1
                or any(int(s.counts[0]) for s in model.paths.values())
            ):
                raise ArithmeticError("Non-finite calibration or SS2D saturation")
            curve.append({"epoch": epoch, "objective": value, "switch_fraction": rate})
            if value < best:
                snapshot = [p.detach().clone() for p in model.params]
                best = value
                chosen = epoch
            print(
                key,
                prefix,
                opt,
                curve[-1],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    with torch.no_grad():
        for param, arr in zip(model.params, snapshot, strict=True):
            param.copy_(arr)
        detail = {
            "epochs": curve,
            "retained": chosen,
            "fit": len(train),
            "distinct_people": len(seen),
            "per_epoch": samples,
            "optimizer_steps": epochs * math.ceil(samples / batch),
            "check": len(valid),
            "scans": {k: v.counts.tolist() for k, v in model.paths.items()},
        }
        return model.save(key, tags, args, detail, pixels[:batch])


def main(keys, job, options, n, seed, epochs, batch):
    prepare()
    bank = Bank(TAG)
    if (
        (bank.root / "locked.json").exists()
        or not job.isalpha()
        or set(options) - set(OPTIONS)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Frozen or invalid experiment")
    crops, record = fit_crops(n, seed, True)
    ref = teacher(bank, crops)
    pixels = torch.cat(crops).cuda()
    plans = {}
    for i, key in enumerate(keys):
        if key.split("_")[-1] != "w8":
            raise ValueError("Expected frozen W8 reader")
        cases = {}
        for opt in options:
            cases[opt] = optimize(
                bank, key, job + str(i), opt, epochs, pixels, ref, record, batch
            )
        plans[key] = {"cases": cases}
    receipt(bank.root / f"global_{job}.json", plans)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--job", required=True)
    p.add_argument("--options", default="vmr")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=1221)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    main(a.keys, a.job, a.options, a.n, a.seed, a.epochs, a.batch)
