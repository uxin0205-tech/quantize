"""Compare packed GPU storage with fully expanded grids, including every product output."""

import argparse
import gc
import hashlib
import importlib
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime.jit import JITFunction

from archive import setup_env
from bitstorage import TABLE_TAG, pack
from infer import IntegersOnly, example, network
from infer import digest as output_digest
from region_layout import read

from .ans_fit import cases
from .data import digest, study
from .m04_data import receipt
from .precision import intermediate, scenarios
from .resident_build import stage
from .resident_codec import codes, decode_groups, read_weight


@contextmanager
def standalone(folder):
    """Import the standalone files by their CLI names only for the duration of loading."""
    names = {f.stem for f in folder.glob("*.py")}
    prior = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, str(folder))
    try:
        yield importlib.import_module("infer")
        for k in names.intersection(sys.modules):
            if Path(sys.modules[k].__file__).parent != folder:
                raise ValueError(("Wrong standalone import", k))
    finally:
        sys.path.remove(str(folder))
        for k in names:
            sys.modules.pop(k, None)
        sys.modules.update(prior)


def choices(tag, folder):
    options = {k: (k, key, None) for k, key in cases(tag).items()}
    if tag == "m04":
        profiles = read(folder / "profiles.json")["settings"]
        options.update(
            {
                "inputs_" + profile: ("compact", options["compact"][1], info["key"])
                for profile, info in profiles.items()
            }
        )
    return options


def load(tag, folder, option, profile, packed, root=None):
    name, k, inputs = option
    if not packed:
        found, model = network((root or study(tag)) / "packed" / k)
        if inputs:
            from .act_formal import apply_input

            apply_input(model, inputs)
    else:
        with standalone(folder) as runtime:
            if inputs:
                model, record = importlib.import_module("activation_infer").load_model(
                    profile.removeprefix("inputs_")
                )
                if record["key"] != inputs:
                    raise ValueError("Different activation codec")
                found = "m04"
            else:
                found, model = runtime.network(folder / "weights" / name)
    if found != tag or model.unused:
        raise ValueError("Wrong inference graph")
    return model


@triton.jit
def _extract(Q, OUT, COUNT, WB: tl.constexpr, BOOK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = read_weight(Q, i, i < COUNT, WB, BOOK)
    tl.store(OUT + i, v, i < COUNT)


def extract(buf, count, bits, book):
    out = torch.empty(count, device="cuda", dtype=torch.int8)
    _extract[(triton.cdiv(count, 512),)](buf, out, count, bits, book, 512)
    return out


def synthetic():
    counts = Counter()
    for bits in range(3, 8):
        for book in (True, False):
            span = 2**bits
            for n in (1, 3, 7, 8, 9, 63, 129, 257, 513, 8 * span + 5):
                shape = (3, 1, n)
                nids = 3 * n
                i = np.arange(nids)
                ids = ((i // 8 + 3 * (i % 8)) % span).astype(np.uint8)
                fields = {
                    "mult": np.array([127, -1, 9], np.int8),
                    "shift": np.array([11], np.int8),
                    "stream": pack(ids, bits),
                    "codec": np.array([bits + int(book) * TABLE_TAG], np.int8),
                }
                if book:
                    table = np.arange(-span // 2, span // 2, dtype=np.int8) * np.int8(
                        2 if span < 128 else 1
                    )
                    fields["alphabet"] = table
                    expected = table[ids]
                else:
                    expected = np.where(
                        ids < span // 2, ids.astype(int), ids.astype(int) - span
                    )
                data = decode_groups(fields, nids)
                for part in range(3):
                    _, q, m, g, b, lut = codes(data, shape, part)
                    actual = (
                        extract(torch.from_numpy(q).cuda(), n, b, lut).cpu().numpy()
                    )
                    if (
                        m.tolist() != [int(fields["mult"][part])]
                        or g != n
                        or b != bits
                        or lut != book
                        or not np.array_equal(actual, expected.reshape(3, n)[part])
                    ):
                        raise ValueError(
                            ("Directional tail error", bits, book, n, part)
                        )
                    counts[f"{bits}_" + ("table" if book else "uniform")] += n
            for bad in (
                dict(fields, mult=np.int8([1, 0, 1])),
                dict(fields, stream=fields["stream"][:-1]),
                dict(fields, codec=np.array([2], np.int8)),
            ):
                try:
                    decode_groups(bad, nids)
                except ValueError:
                    counts["rejected"] += 1
                else:
                    raise ValueError("Malformed stream accepted")
    return dict(counts)


def products(net):
    records = dict(net.layers)
    for site, block in getattr(net, "scans", {}).items():
        for j, pair in enumerate(block[3]):
            for i, v in enumerate(pair):
                records[f"{site}.{j}.{i}"] = v
    return {k: getattr(op, "op", op) for k, op in records.items()}


def matrices(ref, actual, decode_extra=None):
    a, b = products(ref), products(actual)
    if a.keys() != b.keys():
        raise ValueError("Different products")
    tally = Counter()
    widths = Counter()
    for name, q in b.items():
        parent = a[name]
        length = parent.q.numel()
        mult = q.mul
        if decode_extra is not None and q.wbits == 2:
            flat, table, side, *decoded = decode_extra(q, length)
            if decoded:
                (mult,) = decoded
            tally.update(selector_bytes=side)
        else:
            flat = extract(q.q, length, q.wbits, q.wbook)
            table = (1 << q.wbits) if q.wbook else 0
            side = 0
        if (
            not torch.equal(flat, parent.q.flatten())
            or not torch.equal(mult, parent.mul)
            or not torch.equal(q.bias, parent.bias)
            or (q.wg, q.g, q.shift) != (parent.wg, parent.g, parent.shift)
        ):
            raise ValueError(("Wrong grid or affine parameters", name))
        if q.q.numel() != table + side + (length * q.wbits + 7) // 8:
            raise ValueError("Unexpected grid size")
        tally.update(
            products=1,
            coefficients=length,
            device_bytes=q.q.numel(),
            book_bytes=table,
            multipliers=q.mul.numel(),
        )
        widths[q.wbits] += length
    return {**tally, "counts_by_bits": {str(k): v for k, v in widths.items()}}


class Trace:
    def __init__(self, name, product, log):
        self.name = name
        self.product = product
        self.log = log

    def output(self, y):
        self.log.append((self.name, y.clone()))
        return y

    def __call__(self, x):
        return self.output(self.product(x))

    def codes(self, a, s):
        return self.output(self.product.codes(a, s))


@contextmanager
def recorded(net):
    log = []
    backup = dict(net.layers)
    paths = []
    try:
        for name, p in backup.items():
            net.layers[name] = Trace(name, p, log)
        for site, spec in getattr(net, "scans", {}).items():
            path = spec[3]
            paths.append((path, list(path)))
            for j, (a, b) in enumerate(path):
                path[j] = (
                    Trace(f"{site}.{j}.0", a, log),
                    Trace(f"{site}.{j}.1", b, log),
                )
        yield log
    finally:
        net.layers.update(backup)
        for path, old in paths:
            path[:] = old


def real_batch(tag):
    if tag == "s16":
        setup_env(tag)
        from metrics import batches, images_for

        items = images_for("A")
        locations = np.linspace(0, len(items) - 1, 11, dtype=int)
        x = np.stack(
            [r[0] for b in batches([items[i] for i in locations], 4) for r in b]
        )
        return torch.from_numpy(x).cuda(), hashlib.sha256(x.tobytes()).hexdigest()
    from .m04_data import prepare
    from .m04_external import ORIGIN

    prepare()
    sys.path.insert(0, str(ORIGIN))
    from transfer import ball_samples

    prior = read(study(tag) / "secondary/cli.json")
    points = set(prior["locations"])
    x = np.stack([img for j, (img, _, _) in enumerate(ball_samples()) if j in points])
    a = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
    sha = hashlib.sha256(a.tobytes()).hexdigest()
    if sha != prior["rgb_sha256"]:
        raise ValueError("Expected the original video samples")
    return torch.from_numpy(a).cuda(), sha


def verify_equal(tag, ref, packed, x, trace, inspect):
    if trace:
        with recorded(ref) as a, recorded(packed) as b:
            y = ref(x)
            with patch.object(JITFunction, "run", inspect):
                z = packed(x)
        count = 0
        for (s, u), (t, v) in zip(a, b, strict=True):
            if (
                s != t
                or u.dtype != v.dtype
                or u.shape != v.shape
                or not torch.equal(u, v)
            ):
                raise ValueError(("Product mismatch", s, t))
            count += u.numel()
        result = {"product_calls": len(a), "product_outputs": count}
    else:
        y = ref(x)
        with patch.object(JITFunction, "run", inspect):
            z = packed(x)
        result = {}
    if y.keys() != z.keys() or any(
        y[k].dtype != v.dtype or not torch.equal(y[k], v) for k, v in z.items()
    ):
        raise ValueError("Different model outputs")
    if tag == "m04" and not torch.equal(ref.counts, packed.counts):
        raise ValueError("Different scan clipping")
    return {**result, "outputs": output_digest(z)}


def run_one(
    tag,
    folder,
    label,
    option,
    batch,
    real,
    compiled,
    cache,
    *,
    root=None,
    decode_extra=None,
):
    ref = load(tag, folder, option, label, False, root)
    used = set()
    counts = Counter()
    execute = JITFunction.run

    def inspect(f, *args, **kwargs):
        k = execute(f, *args, **kwargs)
        if not kwargs["warmup"]:
            if k.hash not in cache:
                cubin = hashlib.sha256(k.asm["cubin"]).hexdigest()
                compiled[cubin] = intermediate(k.asm, f.__name__)
                cache[k.hash] = cubin
            used.add(cache[k.hash])
            counts[f.__name__] += 1
        return k

    with IntegersOnly() as guard:
        model = load(tag, folder, option, label, True)
        check = verify_equal(tag, ref, model, batch, True, inspect)
        observed = verify_equal(tag, ref, model, real, False, inspect)
        params = matrices(ref, model, decode_extra)
        torch.cuda.synchronize()
    row = {
        "model": option[0],
        "key": option[1],
        "activation": option[2],
        "weights": params,
        "probe": check,
        "real": observed,
        "torch_ops": guard.ops,
        "torch_types": sorted(guard.types),
        "calls": dict(counts),
        "kernels": sorted(used),
    }
    if tag == "m04":
        row["scans"] = model.counts.tolist()
        if any(x[0] for x in row["scans"]) or sum(
            x[1] for x in row["scans"]
        ) != 847872 * (len(batch) + len(real)):
            raise ValueError(("Review scan counts", label))
    return row


def audit(tag, folder, work):
    options = choices(tag, folder)
    compiled, cache, values = {}, {}, {}
    synthetic_results = synthetic()
    print("Synthetic misaligned directions", synthetic_results, flush=True)
    real, rgb = real_batch(tag)
    inputs = scenarios(tag)
    for name, option in options.items():
        d = run_one(tag, folder, name, option, inputs, real, compiled, cache)
        values[name] = d
        print("Verified", name, d["weights"], d["probe"]["product_outputs"], flush=True)
    receipt(
        work / "verified.json",
        {
            "package": digest(folder / "SHA256SUMS"),
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
            "synthetic": synthetic_results,
            "batch": len(inputs),
            "real": len(real),
            "rgb": rgb,
            "cases": values,
            "triton_cubin": compiled,
        },
    )


def benchmark(tag, folder, work, *, opts=None, root=None):
    if opts is None:
        opts = choices(tag, folder)
    records = {}
    models = {}
    pixel = example(tag)
    for k, v in opts.items():
        for packed in (False, True):
            label = k + ("_packed" if packed else "_expanded")
            gc.collect()
            torch.cuda.synchronize()
            prior = torch.cuda.memory_allocated()
            model = load(tag, folder, v, k, packed, root)
            torch.cuda.synchronize()
            resident = torch.cuda.memory_allocated() - prior
            fields = products(model)
            data = sum(op.q.numel() * op.q.element_size() for op in fields.values())
            models[label] = model
            records[label] = {
                "model": k,
                "packed": packed,
                "resident_bytes": resident,
                "grid_bytes": data,
            }
        a, b = (models[k + s] for s in ("_expanded", "_packed"))
        if output_digest(a(pixel)) != output_digest(b(pixel)):
            raise ValueError(("Mismatched benchmarks", k))
        print(
            "Allocated",
            k,
            *(records[k + s]["resident_bytes"] for s in ("_expanded", "_packed")),
            flush=True,
        )
    warmup = 6
    n = 48
    labels = list(models)
    for batch in (1, 8):
        x = pixel.repeat(batch, 1, 1, 1)
        for _ in range(warmup):
            for model in models.values():
                model(x)
        torch.cuda.synchronize()
        for label, model in models.items():
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            model(x)
            torch.cuda.synchronize()
            records[label][str(batch)] = {
                "additional_peak_bytes": torch.cuda.max_memory_allocated() - start
            }
        times = {q: [] for q in labels}
        rng = np.random.default_rng(1224 + batch)
        for _ in range(n):
            # Randomize both the order of pairs and who runs first per pair.
            pairs = list(opts)
            rng.shuffle(pairs)
            for k in pairs:
                order = [k + "_packed", k + "_expanded"]
                if rng.integers(2):
                    order.reverse()
                for label in order:
                    start = time.perf_counter_ns()
                    models[label](x)
                    torch.cuda.synchronize()
                    times[label].append((time.perf_counter_ns() - start) / 1e6)
        for label, array in times.items():
            low, mid, high = np.percentile(array, [10, 50, 90])
            records[label][str(batch)].update(
                p10_ms=float(low),
                median_ms=float(mid),
                p90_ms=float(high),
                samples_ms=array,
            )
            print(batch, label, round(mid, 3), flush=True)
    receipt(
        work / "benchmark.json",
        {
            "package": digest(folder / "SHA256SUMS"),
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "triton": triton.__version__,
            "warmup": warmup,
            "samples": n,
            "models": records,
        },
    )


@torch.inference_mode()
def main(tag, mode):
    folder = stage(tag)
    if mode == "audit":
        audit(tag, folder, folder.parent)
    else:
        benchmark(tag, folder, folder.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("m04", "s16"))
    p.add_argument("mode", choices=("audit", "bench"))
    args = p.parse_args()
    main(args.tag, args.mode)
