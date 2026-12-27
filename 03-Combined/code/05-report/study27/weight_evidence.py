"""Read integer checkpoints and cached calibration moments on CPU only.

Run via the pose environment, with CUDA_VISIBLE_DEVICES="" and one BLAS thread.
No images, names of people, samples of the weights, or fitted tensors are exported.
All divisions here are offline descriptive statistics, outside the inference path.
"""

import csv
import math
from contextlib import ExitStack
from statistics import median

import numpy as np

from adaptive.storage import Bank
from bitstorage import decode_groups
from final06.protocol import read, sha
from final06.trim import EXPECTED
from region_layout import REGIONS

from .share import SHARE, M, Y, save_table

TARGET = {
    "s16": (8724416, 7416064, 1392128, 2241920),
    "m04": (7490160, 3210240, 2293760, 83308),
}
CODES = ("w4", "lsq4", "sd4", "lssd4", "j4", "h4", "n4", "t4", "f4")
BINS = np.arange(-6, 6.01, 0.25)


def decode(block, n, count):
    arr = decode_groups(block, n)
    if arr["tail"].size or count % arr["grid"].shape[-1]:
        raise ValueError("A sparse tail or a partial group needs a different decoder")
    mult = arr["mult"].astype(float).reshape(-1, 1)
    step = np.ldexp(np.where(mult < 0, -mult / 16, mult), -int(arr["shift"].item()))
    x = arr["grid"] * step
    if not np.isfinite(x).all() or x.size != n:
        raise ValueError("Invalid matrix")
    return x[: count // x.shape[1]]


def calibration(source, tag, key, d):
    """Same block diagonal E[xx^T] for every candidate within one matrix."""
    h = []
    full = []
    groups = set()
    for f in source:
        attr = "global" if tag == "s16" else "flat"
        code = f"{key}_{attr}_H"
        raw = f[code]
        e = f[code + "_e"].astype(int)
        if tag == "s16":
            groups.add(int(f[key + "_groups"].item()))
            u = raw
        else:
            g, c, _ = raw.shape
            groups.add(g)
            full.append(np.ldexp(raw.astype(float), -e[:, None, None]))
            k = c // d
            u = (
                raw.reshape(g, k, d, k, d)
                .diagonal(axis1=1, axis2=3)
                .transpose(0, 3, 1, 2)
                .reshape(g * k, d, d)
            )
            e = np.repeat(e, k)
        h.append(np.ldexp(u.astype(float), -e[:, None, None]))
    (g,) = groups
    gram = sum(h) / len(h)
    if gram.shape[0] % g or gram.shape[-2:] != (d, d) or not np.isfinite(gram).all():
        raise ValueError(("Unexpected second moments", tag, key, d, gram.shape))
    # MambaPose retained the complete second moment for each operator group.
    return g, gram, (sum(full) / len(full) if full else None)


def energy(x, g, gram):
    # W is ordered as convolution group / output channel / input block / within block.
    # Rearrange to (group * input block, output channel, within block).
    n = gram.shape[0]
    mat = (
        x.reshape(g, -1, n // g, x.shape[1])
        .transpose(0, 2, 1, 3)
        .reshape(n, -1, x.shape[1])
    )
    return max(0.0, float(np.sum((mat @ gram) * mat)))


def measured_methods(bank, dest):
    """Use every individually evaluated option, including the 3-bit controls."""

    def table(name):
        with (dest / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    index = {r["method"]: r["source_sha256"] for r in table("method-key.csv")}
    by_zone = {zone: set() for zone in REGIONS[bank.tag]}
    for r in table("region-tests.csv"):
        method, zone = r["method"], r["zone"]
        if not method:
            continue
        if bank.info(method)["sha256"] != index[method]:
            raise ValueError(
                ("Different quantization parameters", bank.tag, zone, method)
            )
        by_zone[zone].add(method)
    return by_zone


def add_matrix(bank, key, z, ref, cache, additional):
    tag = bank.tag
    e = bank.entries[key]
    n = math.prod(e["shape"])
    name = e["name"]
    raw = ref["weights"][name]
    deployed = n // 80 if name in EXPECTED else n
    if (n, z) != (raw["count"], raw["zone"]) or (
        deployed != n and e["shape"] != [80, 256, 1, 1]
    ):
        raise ValueError((name, n, z))
    x = decode(bank.data("w8")[key], n, deployed)
    d = x.shape[1]
    if d != raw["span"]:
        raise ValueError("Grouping changed")
    rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    scaled = x / np.maximum(rms, 1e-15)
    ratio = np.abs(scaled)
    tail = ratio > 3
    sse = float((x * x).sum())
    if sse == 0:
        raise ValueError("Zero matrix")
    row = {
        "zone": z,
        "matrix": name,
        "group_size": d,
        "source_n": n,
        "source_near_zero": raw["abs_lt_025rms"],
        "source_tail": raw["abs_gt_3rms"],
        "source_rms_p95_over_p05": raw["rms_95_05"],
        "n": deployed,
        "near_zero": int((ratio < 0.25).sum()),
        "tail": int(tail.sum()),
        "zero_groups": int((rms == 0).sum()),
        "w8_energy": sse,
        "w8_tail_energy": float(np.square(x[tail]).sum()),
    }
    histogram = np.histogram(scaled.clip(-6, 6), bins=BINS)[0]
    groups, H, full = calibration(cache, tag, key, d)
    base = energy(x, groups, H)
    if full is not None:
        width = full.shape[-1]
        if full.shape != (groups, width, width) or width % d:
            raise ValueError(("Full input layout mismatch", key))
        full_base = energy(x.reshape(-1, width), groups, full)
        if not np.isfinite(full_base) or full_base <= 0:
            raise ValueError(("Invalid full input energy", key))
    if base <= 0:
        raise ValueError((name, "No signal"))
    if tag == "s16":
        extras = ("l4", "p6", "t6", "p7", "t7") + (("z1fp",) if z == "pose" else ())
    else:
        extras = ("p4", "b4", "v4", "t6", "f6", "c7", "p7") + (
            ("m4", "d4") if z == "ss2d" else ()
        )
    methods = CODES + extras + tuple(sorted(additional - set(CODES + extras)))
    for m in methods:
        trial = decode(bank.data(m)[key], n, deployed)
        if trial.shape != x.shape:
            raise ValueError((name, m, trial.shape, x.shape))
        delta = trial - x
        row[f"{m}_weight_pct"] = 100 * math.sqrt(float(np.square(delta).sum()) / sse)
        row[f"{m}_input_pct"] = 100 * math.sqrt(energy(delta, groups, H) / base)
        if full is not None:
            value = 100 * math.sqrt(
                energy(delta.reshape(-1, width), groups, full) / full_base
            )
            if not np.isfinite(value) or (
                width == d
                and not math.isclose(value, row[f"{m}_input_pct"], abs_tol=1e-9)
            ):
                raise ValueError(("Inconsistent full input check", key, m))
            row[f"{m}_full_pct"] = value
    return row, histogram


def run(tag):
    b = Bank(tag)
    site = Y if tag == "s16" else M
    dest = SHARE / site / "data"
    methods = measured_methods(b, dest)
    base = b.root / "moments_1220"
    ref = read(base / "summary.json")
    if ref["source"] != b.origin.meta["source_sha256"] or b.origin.meta["steps"] != 24:
        raise ValueError("Different model or different LSQ budget")
    records = []
    distributions = []
    matrix_rows = []
    with ExitStack() as stack:
        cache = []
        for dom, item in ref["data"].items():
            file = base / (dom + ".npz")
            if sha(file) != item["sha256"]:
                raise ValueError("Calibration cache changed")
            cache.append(stack.enter_context(np.load(file, allow_pickle=False)))
        for z, expected in zip(REGIONS[tag], TARGET[tag], strict=True):
            rows = []
            hist = np.zeros(len(BINS) - 1, dtype=np.int64)
            books = set()
            for k, v in b.matrices.items():
                if v != z:
                    continue
                r, h = add_matrix(b, k, z, ref, cache, methods[z])
                rows.append(r)
                hist += h
                books.add(tuple(int(i) for i in b.data("t4")[k]["alphabet"]))
            (book,) = books
            if len(book) != 16 or not 0 in book or sorted(book) != list(book):
                raise ValueError("Wrong table")

            def total(col, region_rows=rows):
                return sum(x[col] for x in region_rows)

            n = total("n")
            if int(hist.sum()) != n or n != expected:
                raise ValueError((z, n, expected))
            matrix_rows.extend(rows)
            r = {
                "zone": z,
                "matrices": len(rows),
                "n": n,
                "share_pct": 100 * n / sum(TARGET[tag]),
                "source_n": total("source_n"),
                "source_near_zero_pct": 100
                * total("source_near_zero")
                / total("source_n"),
                "source_tail_pct": 100 * total("source_tail") / total("source_n"),
                "near_zero_pct": 100 * total("near_zero") / n,
                "tail_pct": 100 * total("tail") / n,
                "zero_groups": total("zero_groups"),
                "tail_energy_pct": 100 * total("w8_tail_energy") / total("w8_energy"),
                "t4_grid": " ".join(map(str, book)),
            }
            for k in rows[0]:
                if k.endswith(("_weight_pct", "_input_pct", "_full_pct")):
                    r["median_" + k] = median(x[k] for x in rows)
            records.append(r)
            distributions.extend(
                {
                    "zone": z,
                    "left": a,
                    "right": u,
                    "n": int(i),
                    "share_pct": 100 * i / n,
                }
                for a, u, i in zip(BINS[:-1], BINS[1:], hist, strict=True)
            )
            print(
                tag,
                z,
                len(rows),
                n,
                "near,tail,energy",
                *[
                    round(r[k], 3)
                    for k in ("near_zero_pct", "tail_pct", "tail_energy_pct")
                ],
            )
    if len(matrix_rows) != len(b.matrices) or len(matrix_rows) != len(ref["weights"]):
        raise ValueError("Some matrices were skipped")
    save_table(dest / "weight-matrices.csv", matrix_rows)
    save_table(dest / "weight-regions.csv", records)
    save_table(dest / "weight-histogram.csv", distributions)


def main():
    for t in TARGET:
        run(t)


if __name__ == "__main__":
    main()
