"""Enumerate legal multipliers and reconstruct inherited rows independently."""

import numpy as np
import torch

from .scale6_nested import Nested
from .scale6_snap import LEGAL, signed
from .two_check import BOOKS, independent
from .two_fit import encoded


def check():
    rng = np.random.default_rng(1241)
    torch.set_num_threads(1)
    tested = 0
    cases = 0
    for groups, rows, b, d, factor in (
        (3, 4, 1, 7, 1),
        (1, 5, 4, 9, 2),
        (1, 21, 4, 16, 4),
        (2, 7, 6, 3, 3),
    ):
        c = b * d
        w = torch.tensor(rng.normal(size=(groups, rows, c)) * 0.02, dtype=torch.float32)
        root = rng.normal(size=(groups, c, c))
        H = torch.tensor(
            root @ root.transpose(0, 2, 1) + np.eye(c) * 0.1, dtype=torch.float32
        )
        n = groups * rows * b // factor
        choice = rng.integers(0, 4, n)
        tables = np.array([BOOKS[k]["values"] for k in "ZRDH"], np.int8)
        q = tables[choice[:, None], rng.integers(4, size=(n, d * factor))]
        m = rng.choice(LEGAL, n)
        shift = 17
        fields = encoded(
            "adapt2",
            torch.from_numpy(q),
            torch.from_numpy(signed(m)),
            shift,
            choice,
            BOOKS,
        )
        z = Nested(w, H, d, fields, BOOKS)
        init = (q * m[:, None]).reshape(w.shape)
        if not np.array_equal(z.w.numpy() - z.err(*z.base).numpy(), init):
            raise ValueError("Inherited weights changed")
        state = z.base
        for meth in ("scale", "proposal", "feedback"):
            prior = state if meth == "feedback" else z.base
            state = z.improve(meth, prior)
            f, r, rec = z.export(state, BOOKS)
            grid = independent(dict(f), w.numel())
            mult = f["mult"].astype(np.int64)
            t = np.where(mult < 0, -mult, mult * 16)
            residual = w.numpy() - (grid * t[:, None]).reshape(w.shape) * 2.0 ** (
                -shift - 4
            )
            err = ((residual @ H.numpy()) * residual).sum(-1)
            if (
                not np.allclose(residual, r, atol=1e-7)
                or not np.allclose(err, z.loss(state).numpy() * z.factor**2)
                or rec["worst_increase"] > 0
            ):
                raise ArithmeticError("Invalid residual or error")
            cases += w.numel()
            if meth == "scale" and (rec["selector_updates"] or rec["grid_updates"]):
                raise ValueError("Moved something other than the scale")
            if b > 1 or meth == "feedback":
                continue
            for g, i in np.ndindex(groups, rows):
                candidates = z.base[0][g, i].numpy()
                if meth == "proposal":
                    candidates = np.vstack((candidates, z.pool[g, 0, i].numpy()))
                expanded = (candidates[:, None, :] * LEGAL[None, :, None]).reshape(
                    -1, d
                )
                errors = w[g, i].numpy() - expanded * 2.0 ** (-shift - 4)
                best = ((errors @ H[g].numpy()) * errors).sum(-1).min()
                if abs(best - err[g, i]) > 1e-9:
                    raise ValueError("Nonoptimal single-group proposal")
                tested += len(expanded)
    print("Verified", tested, "discrete choices and", cases, "decoded coefficients")


if __name__ == "__main__":
    check()
