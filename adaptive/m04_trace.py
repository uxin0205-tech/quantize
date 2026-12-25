"""Calibration-only observer of effective integer inputs in the actual M04 graph.

Rows have shape [directions or depthwise groups, batch, positions, width].
A callback observes the W8 teacher without replacing any arithmetic in its graph.
"""

from collections import defaultdict
from typing import NamedTuple

import torch
import triton
from torch.nn.functional import pad

from integer_ops import matmul, recode, rshift
from m04_integer import P, U, _scan_inputs, interp


class Rows(NamedTuple):
    x: torch.Tensor
    y: torch.Tensor | None
    positions: torch.Tensor | None


def effective(a, step, g):
    return (a.int().unflatten(-1, (-1, g)) * step.int().unsqueeze(-1)).flatten(-2)


def gather(x, pos):
    return x[torch.arange(len(pos), device=pos.device)[:, None], pos]


def patches(raw, out, module, pos, save_output):
    """The product kernel uses OIHW weights on padded NHWC inputs."""
    r, p, s = module.r, module.padding, module.stride
    if pos is not None:
        b, h, w, o = out.shape
        if p:
            raw = pad(raw, (0, 0, p, p, p, p))
        view = raw.unfold(1, r, s).unfold(2, r, s)
        if view.shape[:3] != (b, h, w):
            raise ValueError("Window stride or padding")
        x = view[torch.arange(b, device=pos.device)[:, None], pos // w, pos % w]
        y = gather(out.flatten(1, 2), pos) if save_output else None
        x = x.flatten(3) if module.depth else x.flatten(2).unsqueeze(2)
        x = x.permute(2, 0, 1, 3)
        y = (
            y.view(b, -1, len(x), o // len(x)).permute(2, 0, 1, 3)
            if save_output
            else None
        )
    else:
        if r != 1 or module.depth or s != 1:
            raise ValueError("Missing window")
        x = raw.reshape(len(raw), -1, raw.shape[-1])[None]
        y = out.reshape(len(out), -1, out.shape[-1])[None] if save_output else None
    return Rows(x.contiguous(), y.contiguous() if save_output else None, pos)


def attention(net, q, k, v):
    def split(x):
        return x.reshape(len(x), -1, 8, 32).transpose(1, 2)

    scores = matmul(split(q), split(k).transpose(-2, -1))
    s = (
        rshift((scores - scores.amax(-1, keepdim=True)) * 5793, 15 + P)
        .clamp(-16 * U, 0)
        .int()
    )
    w = interp(s, net.lut["exp"], 4096)
    return w.float() / w.sum(-1, keepdim=True)


def retention(x, delta, b, c, skip, bias, curves, softplus, *_):
    """Input sensitivity of the recurrent branch using the deployed integer LUT.

    The vector R is the squared norm of the column of the causal linear map
    from additive state updates to outputs, conditional on fixed reads and gates.
    """
    batch, g, l, d = x.shape
    alpha = torch.empty_like(x, dtype=torch.int16)
    inc = torch.empty_like(x, dtype=torch.int64)
    _scan_inputs[(triton.cdiv(x.numel(), 512),)](
        x,
        delta.contiguous(),
        b.contiguous(),
        bias,
        curves,
        softplus,
        alpha,
        inc,
        x.numel(),
        g,
        d,
        l,
        curves.shape[-1],
        512,
    )
    a = (alpha.int() + 16384).float() / 32768
    c2 = (c.float() / U).square()
    r = torch.zeros((batch, g, d), device=x.device)
    gain = torch.empty_like(c2)
    for i in range(l - 1, -1, -1):
        r = r + c2[:, :, i, None]
        gain[:, :, i] = r.mean(-1)
        r = r * a[:, :, i].square()
    return gain, a, c2


class Capture:
    def __init__(
        self, net, bank, outputs=False, sensitivity=True, regions=None, seed=1220
    ):
        self.net = net
        self.sensor = sensitivity
        self.out = outputs
        self.rng = torch.Generator(device="cuda").manual_seed(seed)
        self.orig_layers = net.layers
        self.orig_scans = net.scans
        self.orig_scan = net.run_scan
        self.orig_attention = net.attend
        self.names = {
            bank.entries[k]["name"]: z
            for k, z in bank.matrices.items()
            if regions is None or z in regions
        }
        self.qsteps = {}
        self.rows = defaultdict(list)
        self.att = []
        self.scan_info = {}
        self.spatial = {}
        self.paths = list(net.scans)

    def step(self, layer, name, direction=None):
        if name not in self.names:
            return layer

        def project(x):
            a, step = recode(x, layer.g)
            out = layer.codes(a, step)
            raw = effective(a, step, layer.g)
            pos = None
            if out.ndim == 4 and not name.startswith("model.model.reader."):
                b, h, w, _ = out.shape
                if (h, w) not in self.spatial:
                    l = h * w
                    if l <= 192:
                        ix = torch.arange(l, device=x.device).expand(b, -1)
                    else:
                        ix = (
                            torch.rand((b, l), device=x.device, generator=self.rng)
                            .topk(64, dim=-1)
                            .indices
                        )
                    self.spatial[h, w] = ix
                pos = self.spatial[h, w]
            obs = patches(raw, out, layer, pos, self.out)
            if direction is not None and len(self.rows[name]) != direction:
                raise ValueError(name)
            self.rows[name].append(obs)
            if self.sensor:
                # Measure overflow caused specifically by the cap on A8 scales.
                counts = torch.stack(
                    [
                        ((x > 127 * 32767) | (x < -127 * 32767)).sum(),
                        (step == 32767).sum(),
                        (a.abs() == 127).sum(),
                    ]
                )
                values = (x.numel(), step.numel(), counts)
                if name in self.qsteps:
                    ne, ns, r = self.qsteps[name]
                    values = (ne + x.numel(), ns + step.numel(), r + counts)
                self.qsteps[name] = values
            return out

        return project

    def scan(self, *args):
        y = self.orig_scan(*args)
        key = self.paths[len(self.scan_info)]
        gain, a, c2 = retention(*args)
        _, order, rev, *_ = self.orig_scans[key]

        def recover(values):
            if len(order) == 4:
                return values.flatten(1, 2)[:, order.flatten().argsort()]
            return (values[:, 0, rev[0]] + values[:, 1, rev[1]]) * 0.5

        self.scan_info[key] = {
            "gain": gain,
            "spatial": recover(gain),
            "c2": c2,
            "alpha": a[..., ::8].contiguous(),
        }
        return y

    def attend(self, q, k, v):
        self.att.append(attention(self.net, q, k, v))
        return self.orig_attention(q, k, v)

    def __enter__(self):
        self.net.layers = {
            name: self.step(layer, name + ".weight")
            for name, layer in self.orig_layers.items()
        }
        self.net.scans = {}
        for key, (i, order, rev, pairs, *tail) in self.orig_scans.items():
            new = [
                (
                    self.step(x, key + ".x_proj_weight", j),
                    self.step(d, key + ".dt_projs_weight", j),
                )
                for j, (x, d) in enumerate(pairs)
            ]
            self.net.scans[key] = (i, order, rev, new, *tail)
        if self.sensor:
            self.net.run_scan = self.scan
            self.net.attend = self.attend
        return self

    def __exit__(self, *args):
        self.net.layers = self.orig_layers
        self.net.scans = self.orig_scans
        if self.sensor:
            del self.net.run_scan, self.net.attend

    def run(self, images):
        self.rows.clear()
        self.att.clear()
        self.scan_info.clear()
        self.spatial.clear()
        out = self.net(images)
        if set(self.rows) != set(self.names):
            raise ValueError(("Incomplete coverage", set(self.rows) ^ set(self.names)))
        for name, items in list(self.rows.items()):
            if name.endswith((".x_proj_weight", ".dt_projs_weight")):
                self.rows[name] = [
                    Rows(
                        torch.cat([v.x for v in items]),
                        torch.cat([v.y for v in items]) if self.out else None,
                        None,
                    )
                ]
        if self.sensor and (len(self.att) != 4 or len(self.scan_info) != 4):
            raise ValueError("Incomplete sensitivity data")
        return out
