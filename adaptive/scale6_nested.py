"""Preserve the parent solution when splitting a weight group, then reduce row error."""

from pathlib import Path

import numpy as np
import torch

from bitstorage import unpack
from region_layout import read

from .data import digest
from .feedback import centered
from .fit import correct_bias
from .grids import transform
from .m04_data import TAG, prepare, receipt
from .m04_fit import Moments, block_diagonal, mixture, original_weights
from .m04_groups import size
from .scale6_codec import values
from .scale6_data import PREVIOUS, ROOT, ScaleBank
from .scale6_fit import verify_fit
from .scale6_snap import LEGAL, signed
from .two_codec import decode_groups
from .two_data import TwoBank
from .two_fit import RATIOS, candidates, encoded

INHERIT = {"scale": "pm16", "proposal": "pb16", "feedback": "pf16"}
REFINE = 5


def sources():
    verify_fit()
    root = PREVIOUS / "bank/adapt2"
    return {
        "ptq": digest(ROOT / "fit.json"),
        "parent": digest(root / "ints.npz"),
        "source": digest(Path(__file__)),
        "passes": 3,
        "refine": REFINE,
    }


def validate():
    doc = read(ROOT / "nested.json")
    if doc["recipe"] != sources() or doc["hashes"] != {
        m: digest(ROOT / "bank" / m / "ints.npz") for m in INHERIT.values()
    }:
        raise ValueError("Nested calibration changed")
    return doc


def seed(fields, w, d):
    decoded = decode_groups(fields, w.numel())
    q = decoded["grid"]
    factor = q.shape[1] // d
    if q.shape[1] % d or factor < 1:
        raise ValueError("New group crosses an old boundary")
    t = values(decoded["mult"])
    c = unpack(fields["choice"], len(t), 2)
    scale = np.repeat(t, factor)
    old = q.astype(np.int32) * t[:, None]
    new = q.reshape(-1, d).astype(np.int32) * scale[:, None]
    if not np.array_equal(old.flatten(), new.flatten()):
        raise ValueError("Grouping changed a coefficient before refinement")
    return q.reshape(-1, d), scale, np.repeat(c, factor)


class Nested:
    def __init__(self, w, H, d, fields, books):
        g, c, _ = H.shape
        b = c // d
        q, t, ids = seed(fields, w, d)
        self.shift = shift = int(fields["shift"].item())
        self.factor = 2.0 ** (-shift - 4)
        self.d = d
        self.b = b
        self.H = H.double()
        device = w.device
        self.w = w.double().view(g, -1, c) / self.factor
        rows = self.w.size(1)
        self.grid = torch.tensor(
            [books[k]["values"] for k in "ZRDH"], device=device, dtype=torch.double
        )
        self.legal = torch.as_tensor(LEGAL, device=device, dtype=torch.double)
        self.mid = (self.legal[1:] + self.legal[:-1]) * 0.5
        self.base = (
            torch.from_numpy(q)
            .to(device=device, dtype=torch.double)
            .view(g, rows, b, d),
            torch.from_numpy(t)
            .to(device=device, dtype=torch.double)
            .view(g, rows, b, 1),
            torch.from_numpy(ids)
            .to(device=device, dtype=torch.long)
            .view(g, rows, b, 1),
        )
        if not torch.equal(
            self.grid[self.base[2].squeeze(-1)].sort(-1).values,
            self.grid[self.base[2].squeeze(-1)],
        ):
            raise ValueError("Codebook order")
        y = transform(w.view(-1, d), g, b)
        pool, _ = candidates(y, block_diagonal(H, d), books, shift)
        n = 4 * len(RATIOS)
        self.pool = pool[:, :, :n].contiguous().view(g, b, rows, n, d)
        self.ids = torch.arange(n, device=device) // len(RATIOS)

    def snap(self, x):
        return self.legal[torch.bucketize(x.contiguous(), self.mid)]

    def err(self, q, s, c):
        return self.w - (q * s).view_as(self.w)

    def loss(self, state):
        err = self.err(*state)
        return ((err @ self.H) * err).sum(-1)

    def proposal(self, j, target, G, kind):
        old, _, old_id = self.base
        q = old[:, :, j, None, :]
        codes = old_id[:, :, j]
        if kind == "proposal":
            q = torch.cat((q, self.pool[:, j].double()), 2)
            codes = torch.cat((codes, self.ids.expand(*codes.shape[:2], -1)), 2)
        energy = ((q.flatten(1, 2) @ G).view_as(q) * q).sum(-1)
        drive = (q * target[:, :, None, :]).sum(-1)
        scales = self.snap(drive / energy.clamp_min(1e-30))
        score = scales * (2 * drive - scales * energy)
        best = score.argmax(-1, keepdim=True)
        return (
            q.gather(2, best[..., None].expand(-1, -1, 1, self.d)).squeeze(2),
            scales.gather(2, best),
            codes.gather(2, best),
        )

    def refine(self, target, G, q, s, ids):
        """A conditional row step, selecting at most one nonzero change per iteration."""
        diag = G.diagonal(dim1=-1, dim2=-2)[:, None, :]
        tables = self.grid[ids[..., 0]]
        mid = (tables[..., 1:] + tables[..., :-1]) * 0.5
        for _ in range(REFINE):
            grad = target - (q * s) @ G
            wanted = q + grad / (diag * s).clamp_min(1e-30)
            loc = (wanted[..., None] > mid[:, :, None, :]).sum(-1)
            alternative = tables.gather(2, loc)
            dx = (alternative - q) * s
            gain = dx * (2 * grad - dx * diag)
            best, where = gain.max(-1, keepdim=True)
            change = (alternative - q).gather(2, where) * (best > 0)
            q = q.scatter_add(2, where, change)
            energy = ((q @ G) * q).sum(-1, keepdim=True)
            drive = (target * q).sum(-1, keepdim=True)
            s = torch.where(energy > 0, self.snap(drive / energy.clamp_min(1e-30)), s)
        return q, s, ids

    def improve(self, kind, state):
        q, s, ids = [v.clone() for v in state]
        base = self.loss(state)
        for turn in range(3):
            grad = self.err(q, s, ids) @ self.H
            for j in range(self.b) if turn != 1 else reversed(range(self.b)):
                section = slice(j * self.d, (j + 1) * self.d)
                row = self.H[:, section]
                G = row[:, :, section]
                old = q[:, :, j] * s[:, :, j]
                target = grad[:, :, section] + old @ G
                if kind == "feedback":
                    alt, step, choice = self.refine(
                        target, G, q[:, :, j], s[:, :, j], ids[:, :, j]
                    )
                else:
                    alt, step, choice = self.proposal(j, target, G, kind)
                diff = alt * step - old
                gain = (diff * (2 * grad[:, :, section] - diff @ G)).sum(
                    -1, keepdim=True
                )
                valid = gain > 0
                grad -= torch.where(valid, diff, 0.0) @ row
                q[:, :, j] = torch.where(valid, alt, q[:, :, j])
                s[:, :, j] = torch.where(valid, step, s[:, :, j])
                ids[:, :, j] = torch.where(valid, choice, ids[:, :, j])
        loss = self.loss((q, s, ids))
        if not torch.isfinite(loss).all():
            raise ArithmeticError("Nonfinite refinement")
        mask = (loss < base)[:, :, None, None]
        result = tuple(
            torch.where(mask, new, old)
            for new, old in zip((q, s, ids), state, strict=True)
        )
        cost = self.loss(result)
        if (cost > base).any() or (cost > self.loss(self.base)).any():
            raise ArithmeticError("Lost the inherited solution")
        return result

    def export(self, state, books):
        q, t, ids = state
        fields = encoded(
            "adapt2",
            q.reshape(-1, self.d).char(),
            torch.from_numpy(signed(t.flatten().cpu().numpy())),
            self.shift,
            ids.flatten().cpu().numpy(),
            books,
        )
        initial = self.loss(self.base)
        final = self.loss(state)
        record = {
            "parent": float(initial.sum()) * self.factor**2,
            "final": float(final.sum()) * self.factor**2,
            "rows": initial.numel(),
            "improved": int((final < initial).sum()),
            "groups": t.numel(),
            "scale_updates": int((t != self.base[1]).sum()),
            "selector_updates": int((ids != self.base[2]).sum()),
            "grid_updates": int((q != self.base[0]).sum()),
            "worst_increase": float((final - initial).max()) * self.factor**2,
        }
        return fields, self.err(*state).float() * self.factor, record


@torch.no_grad()
def main():
    if (ROOT / "finalists.json").exists():
        raise ValueError("Nominations closed")
    prepare()
    recipe = sources()
    bank = ScaleBank()
    parent = TwoBank().data("adapt2")
    books = read(PREVIOUS / "fit.json")["histograms"]["backbone"]["books"]
    stats = Moments(bank)
    weights = original_weights(bank)
    out = {m: {} for m in INHERIT}
    diagnostics = {m: {} for m in INHERIT}
    for k, z in bank.matrices.items():
        if z != "backbone":
            continue
        name = bank.entries[k]["name"]
        w = weights[name].detach().float().contiguous()
        original = stats.meta["weights"][name]["span"]
        d = size(w.shape, original, 16)
        has_bias = name.endswith(".weight") and name[:-6] + "bias" in weights
        raw, mu = mixture(stats.gather(k), "flat")
        H = centered(raw, mu, original, has_bias)
        model = Nested(w, H, d, parent[k], books)
        state = model.base
        for kind in INHERIT:
            state = model.improve(kind, state if kind == "feedback" else model.base)
            f, err, r = model.export(state, books)
            out[kind][k] = f
            if has_bias:
                bk, bv = correct_bias(
                    bank,
                    name,
                    weights,
                    err.reshape_as(w),
                    mu.reshape(-1, d),
                    len(raw),
                    TAG,
                )
                out[kind][bk] = bv
            diagnostics[kind][k] = {**r, "original": original, "span": d}
        print(
            name,
            *(
                round(
                    100
                    * (1 - diagnostics[j][k]["final"] / diagnostics[j][k]["parent"]),
                    2,
                )
                for j in INHERIT
            ),
            flush=True,
        )
        del model
    for m, p in INHERIT.items():
        spec = {**recipe, "mode": m}
        if not (bank.store / p).exists():
            bank.save(p, 2, out[m], spec, diagnostics[m], regions=["backbone"])
        if bank.info(p)["recipe"] != spec:
            raise ValueError("Calibration differs")
    receipt(
        ROOT / "nested.json",
        {
            "recipe": recipe,
            "hashes": {m: bank.info(m)["sha256"] for m in INHERIT.values()},
        },
    )
    print(validate())


if __name__ == "__main__":
    main()
