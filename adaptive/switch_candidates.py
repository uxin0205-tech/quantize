"""One adjacent weight-code alternative per existing multiplier, frozen before QAT."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from region_layout import ROOT as PROJECT
from region_layout import read

from .data import digest, study
from .feedback import centered
from .levels_features import entry_ids, matrix, on_cpu
from .m04_data import TAG, receipt
from .m04_fit import Moments, mixture
from .routing_data import PARENT, RoutingBank
from .scale6_codec import values
from .two_data import ZONES

ROOT = study(TAG) / "switch"
RULES = "rwx"


def provenance(bank):
    return {
        "teacher": bank.hashes["w8"],
        "parent": bank.hashes[PARENT],
        "expanded": bank.hashes["yplain"],
        "moments": digest(bank.root / "moments_1220/summary.json"),
        "source": digest(Path(__file__)),
        "format": digest(Path(__file__).with_name("levels_features.py")),
        "design": digest(PROJECT / "docs/m04-switch-plan.md"),
    }


def move(ids, codes):
    if codes.shape != (ids.shape[0],) or np.any(codes >= ids.shape[1] * 2):
        raise ValueError("Alternative outside a multiplier group")
    pos = codes.astype(np.int64) // 2
    before = ids[np.arange(len(pos)), pos].astype(np.int64)
    after = before + (codes.astype(np.int64) % 2) * 2 - 1
    if not np.array_equal(before // 4, after // 4):
        raise ValueError("Crossed a selector or endpoint")
    return pos, before, after


def alternatives(row, ids):
    base = ids.astype(np.int32)
    nxt = base[:, :, None] + np.array([-1, 1], np.int32)
    valid = (nxt // 4) == (base[:, :, None] // 4)
    alphabet = row["alphabet"].astype(np.int32)
    step = values(row["mult"]).astype(np.float64) * (2.0 ** (-int(row["shift"][0]) - 4))
    diff = alphabet[nxt.clip(0, 15)] - alphabet[base][:, :, None]
    if np.any((diff == 0) & valid):
        raise ValueError("Duplicate neighbor")
    return torch.from_numpy(diff * step[:, None, None]), torch.from_numpy(valid)


def check(r, H, change, valid, simple, full):
    """Check all moves from selected groups against explicit, full-row losses."""
    g, width, _ = H.shape
    rows = r.reshape(g, -1, width)
    count = width // change.shape[1]
    samples = sorted({0, len(change) // 2, len(change) - 1})
    n = 0
    worst = 0.0
    for i in samples:
        line, slot = divmod(i, count)
        j, k = divmod(line, rows.shape[1])
        col, side = torch.where(valid[i])
        indices = col + slot * change.shape[1]
        v = rows[j, k]
        shifted = v.repeat(len(col), 1)
        shifted[torch.arange(len(col)), indices] -= change[i, col, side]
        for all_losses, direct in (
            (full, (shifted @ H[j] * shifted).sum(1) - (v @ H[j] * v).sum()),
            (simple, shifted.square().sum(1) - v.square().sum()),
        ):
            got = all_losses[i, col, side]
            err = (got - direct).abs() / (1.0 + got.abs() + direct.abs())
            worst = max(worst, float(err.max()))
            if not torch.allclose(got, direct, rtol=1e-7, atol=1e-10):
                raise ArithmeticError(("One-move quadratic mismatch", i, worst))
            n += len(col)
    return {"comparisons": n, "maximum_error": worst}


def candidates(row, ids, r, H, rng):
    n, d = ids.shape
    g, width, _ = H.shape
    if width % d or not torch.equal(H, H.transpose(1, 2)):
        raise ValueError("Asymmetric moment matrix or incomplete rows")
    change, valid = alternatives(row, ids)
    reduced = r.reshape(g, -1, width)
    grad = (reduced @ H).reshape(n, d, 1)
    energy = H.diagonal(dim1=1, dim2=2)[:, None].expand_as(reduced).reshape(n, d, 1)
    simple = (change * (change - 2 * r.reshape(n, d, 1))).masked_fill(~valid, torch.inf)
    full = (change * (energy * change - 2 * grad)).masked_fill(~valid, torch.inf)
    oracle = check(r, H, change, valid, simple, full)
    column = torch.from_numpy(rng.integers(0, d, size=n))
    ix = torch.arange(n)
    result = {
        "r": column * 2 + simple[ix, column].argmin(1),
        "w": simple.flatten(1).argmin(1),
        "x": full.flatten(1).argmin(1),
    }
    measured = {}
    arrays = {}
    for policy, code in result.items():
        a = simple.flatten(1)[ix, code]
        b = full.flatten(1)[ix, code]
        if d > 128 or not torch.isfinite(a + b).all():
            raise ValueError("Invalid adjacent choice")
        code = code.byte().numpy()
        move(ids, code)
        arrays[policy] = code
        measured[policy] = {
            "weight_delta_sum": float(a.sum()),
            "projection_delta_sum": float(b.sum()),
            "locally_better": int((b < 0).sum()),
            "negative_steps": int((code % 2 == 0).sum()),
        }
    measured["equal"] = {
        a + b: int((arrays[a] == arrays[b]).sum()) for a, b in ("rw", "rx", "wx")
    }
    return arrays, {"groups": n, "width": d, "oracle": oracle, **measured}


def load(bank):
    info = read(ROOT / "candidates.json")
    file = ROOT / "candidates.npz"
    if info["provenance"] != provenance(bank) or digest(file) != info["sha256"]:
        raise ValueError("Changed candidate file")
    with np.load(file, allow_pickle=False) as archive:
        data = {p: {k: archive[p + "_" + k] for k in info["rows"]} for p in RULES}
    return info, data


@torch.no_grad()
def build():
    bank = RoutingBank()
    if (ROOT / "candidates.json").exists():
        load(bank)
        return
    ROOT.mkdir(exist_ok=True)
    stats = Moments(bank)
    rows = {}
    arrays = {}
    rng = np.random.default_rng(1220)
    for k, z in sorted(bank.matrices.items()):
        if z not in ZONES:
            continue
        name = bank.entries[k]["name"]
        with patch("adaptive.m04_fit.unpack", on_cpu):
            raw, mu = mixture(stats.gather(k), "flat")
        bias = name.endswith(".weight") and name[:-6] + "bias" in bank.names
        H = centered(raw, mu, stats.meta["weights"][name]["span"], bias).double()
        row = bank.data("yplain")[k]
        teacher = bank.data("w8")[k]
        ids = entry_ids(row, math.prod(bank.entries[k]["shape"]))
        pred = matrix(row, row["alphabet"][ids])
        residual = matrix(teacher, teacher["grid"]).reshape_as(pred) - pred
        options, diag = candidates(row, ids, residual, H, rng)
        rows[k] = {"name": name, "zone": z, **diag}
        for p, a in options.items():
            arrays[p + "_" + k] = a
    if len(rows) != 53 or sum(v["groups"] for v in rows.values()) != 506128:
        raise ValueError("Missing upstream groups")
    file = ROOT / "candidates.npz"
    with file.open("xb") as f:
        np.savez(f, **arrays)
    receipt(
        ROOT / "candidates.json",
        {"provenance": provenance(bank), "rows": rows, "sha256": digest(file)},
    )
    load(bank)
    print(
        len(rows),
        sum(v["oracle"]["comparisons"] for v in rows.values()),
        max(v["oracle"]["maximum_error"] for v in rows.values()),
    )
    for z in ZONES:
        group = [v for v in rows.values() if v["zone"] == z]
        print(
            z,
            sum(v["groups"] for v in group),
            sum(v["equal"]["wx"] for v in group),
            {p: sum(v[p]["locally_better"] for v in group) for p in RULES},
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    build()
