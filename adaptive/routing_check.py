"""An independent block-matrix oracle for the changing pair projection."""

import itertools

import numpy as np
import torch

from .routing_quant import choose, group_error, terms


def oracle(q, H, target, T, old):
    g, c, _ = H.shape
    d = q.shape[-1]
    n = len(q) * d // (g * c)
    b = c // (2 * d)
    a = np.empty(len(target), dtype=np.int64)
    z = np.empty_like(a)
    e = np.empty_like(a)
    total = 0
    groups = 0
    improved = 0
    for r in range(n * g):
        K = H[r // n]
        for i in range(0, b, 2):
            first = r * b + i
            m = min(2, b - i)
            candidate = []
            residual = []
            for j in range(m):
                unit = first + j
                delta = target[unit] - T[unit]
                coeff = q[2 * unit : 2 * unit + 2]
                err = np.zeros((64, c))
                err[:, 2 * (i + j) * d : 2 * (i + j + 1) * d] = (
                    delta[..., None] * coeff
                ).reshape(64, -1)
                dist = np.sum((err @ K) * err, axis=1)
                rank = sorted(range(64), key=lambda l: (dist[l], l != old[unit], l))
                candidate.append(rank[:4])
                residual.append(err)
                a[unit] = rank[0]
                diff = (delta**2).sum(1)
                e[unit] = min(range(64), key=lambda l: (diff[l], l != old[unit], l))
            values = []
            for choice in itertools.product(*candidate):
                err = sum(residual[j][code] for j, code in enumerate(choice))
                values.append((err @ K @ err, choice))
            loss, picks = min(values, key=lambda pair: pair[0])
            z[first : first + m] = picks
            total += loss
            if m == 2:
                groups += 1
                improved += int(loss < values[0][0] - 1e-8)
    return (e, a, z), total, groups, improved


def check(device="cpu"):
    torch.set_num_threads(1)
    rng = np.random.default_rng(1240)
    cases = links = changed = points = 0
    for dirs, taps, columns in ((1, 1, 1), (2, 3, 2), (1, 7, 3), (4, 8, 5), (2, 2, 7)):
        for kind in ("dense", "diagonal", "singular", "empty"):
            n = 3
            c = taps * 2 * columns
            q = rng.integers(-5, 6, (n * dirs * columns * 2, taps)).astype(float)
            if kind == "empty":
                q.fill(0)
            h = rng.integers(-6, 7, (dirs, c, c)).astype(float)
            if kind == "diagonal":
                h *= np.eye(c)
            if kind == "singular":
                h = h[:, :, :2]
            H = h @ h.transpose(0, 2, 1)
            count = len(q) // 2
            # Exact binary fractions make ties unambiguous in all implementations.
            T = rng.integers(1, 64, (count, 64, 2)).astype(float)
            target = rng.integers(1, 1024, (count, 2)) / 16
            T[:, 7] = T[:, 3]
            old = rng.integers(0, 64, size=count)
            old[0] = 7
            target[0] = T[0, 7]
            (ie, ig, ib), exact, pairs, changed_here = oracle(q, H, target, T, old)
            arrays = [torch.as_tensor(v, device=device) for v in (q, H, target, T, old)]
            t, tab, ids = arrays[2:]
            metric, left, cross = terms(*arrays[:2])
            e = choose(t, tab, ids)
            g = choose(t, tab, ids, metric)
            b = choose(t, tab, ids, metric, left, cross)
            for ref, found in ((ie, e), (ig, g), (ib, b)):
                if not np.array_equal(ref, found.cpu().numpy()):
                    raise ValueError(("Different projection", kind, ref, found))
            _, parent = group_error(t, tab, metric, left, cross, g)
            whole, blocks = group_error(t, tab, metric, left, cross, b)
            if float(whole) != exact or (blocks > parent).any() or len(left) != pairs:
                raise ArithmeticError("Invalid neighborhood")
            if kind == "empty" and not torch.equal(b, ids):
                raise ValueError("Dead coefficients changed")
            cases += 1
            points += count
            links += pairs
            changed += changed_here
    if not 0 < changed < links:
        raise ValueError("No changing decisions tested")
    return {"cases": cases, "pairs": points, "blocks": links, "better": changed}


if __name__ == "__main__":
    print(check())
