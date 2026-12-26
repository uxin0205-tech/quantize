"""Measure a fixed four-region integer entropy model on immutable weight payloads."""

import argparse
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from bitstorage import load_fields, unpack
from region_layout import REGIONS, read, region, write

from .ans_decoder import (
    ENTRY,
    INDEX_LANES,
    LOW,
    MAGIC,
    PREFIX,
    STEP_LANES,
    TOTAL,
    R,
    decode,
    index_context,
    layout,
    recover,
    step_context,
    widths,
)
from .data import digest, study
from .dev import BASE
from .selection import verify_ledgers


def cases(tag):
    lock = verify_ledgers(tag)
    items = {
        "w8": BASE,
        **{tier: record["key"] for tier, record in lock["chosen"].items()},
    }
    if tag == "m04":
        items.update(
            {
                "t3": "t3_t3_t3_w8",
                "qa": "qa0vb_qa0vs_qa0vt_w8",
                "qb": "qb0vb_qb0vs_qb0vt_w8",
            }
        )
    elif tag == "s16":
        items["research"] = "t6_n6_l5_j6"
    if not set(items.values()) <= set(lock["formal_keys"]):
        raise ValueError("Models not in locked study")
    return items


def normalize(count):
    """Integer frequencies, at least one slot per observed symbol, ties by code."""
    x = count.astype(np.int64)
    if not x.any():
        x[0] = 1
    used = x > 0
    # Start at the lower integer count. Adjust only the largest unmet shares.
    step = np.maximum(x * TOTAL // x.sum(), used.astype(np.int64))
    while step.sum() != TOTAL:
        residual = x * TOTAL - step * x.sum()
        if step.sum() < TOTAL:
            idx = int(residual.argmax())
            step[idx] += 1
        else:
            residual[step < 2] = np.iinfo(np.int64).max
            idx = int(residual.argmin())
            step[idx] -= 1
    if np.any(step[used] == 0) or np.any(step < 0):
        raise ValueError("Invalid probability")
    return step


def encode(symbols, contexts, sizes, lanes):
    if symbols.shape != contexts.shape or symbols.ndim != 1 or not len(symbols):
        raise ValueError("One context per symbol")
    ids = contexts.astype(np.int32) * 256 + symbols
    counts = np.bincount(ids, minlength=256 * len(sizes)).reshape(len(sizes), 256)
    book = np.zeros_like(counts)
    frequency = []
    for i, n in enumerate(sizes):
        row = normalize(counts[i, :n])
        book[i, :n] = row
        frequency.append(row)
    params = np.stack([book, book.cumsum(1) - book], axis=0).reshape(2, -1)
    if (counts[book == 0] > 0).any():
        raise ValueError("Symbol outside the codebook")
    state = np.full(lanes, LOW, dtype=np.int64)
    bits = []
    for j in range((len(symbols) - 1) // lanes * lanes, -1, -lanes):
        freq, cdf = params[:, ids[j : j + lanes]]
        x = state[: len(freq)]
        flush = x >= freq * ((LOW >> R) << 16)
        bits.append(x[flush].astype("<u2").tobytes())
        x[flush] >>= 16
        quot, rem = np.divmod(x, freq)
        x[:] = (quot << R) + rem + cdf
    if (state < LOW).any() or (state >= (LOW << 16)).any():
        raise ArithmeticError("Bad rANS state")
    meta = np.concatenate(frequency).astype("<u2").tobytes()
    stream = meta + state.astype("<u4").tobytes() + b"".join(reversed(bits))
    return stream, {"frequencies": len(meta), "states": lanes * 4, "bytes": len(stream)}


def prepare(folder):
    header = read(folder / "index.json")
    tag = header["model"]
    values = load_fields(folder, header)
    fields = [name for name, _, _ in header["arrays"]]
    pos = {k: i for i, k in enumerate(fields)}
    items = []
    for e in header["entries"]:
        zone = region(tag, e)
        if not zone:
            continue
        k = e["key"]
        if k + "_codec" in values:
            codec = int(values[k + "_codec"][0])
            bits = codec % 32
            if codec not in (bits, bits + 32) or not 2 <= bits <= 7:
                raise ValueError("Unsupported immutable baseline")
        else:
            bits = 8
        qi = pos[k + ("_stream" if bits < 8 else "_grid")]
        mi = pos[k + "_mult"]
        items.append((qi, mi, list(REGIONS[tag]).index(zone), bits))
    sections = layout(header, items)
    used = set()
    m = []
    q = []
    for qi, mi, _, b, n, g in sections:
        a = values[fields[qi]]
        mult = values[fields[mi]]
        if a.dtype != np.int8 or mult.dtype != np.int8 or mult.size != g:
            raise ValueError("Unexpected storage type")
        m.append(mult.ravel().view(np.uint8))
        q.append(unpack(a, n, b) if b < 8 else a.ravel().view(np.uint8))
        used.update((qi, mi))
    residual = b"".join(
        values[f].tobytes() for i, f in enumerate(fields) if i not in used
    )
    meta = b"".join(ENTRY.pack(*item) for item in items)
    return (
        header,
        meta,
        sections,
        widths(items),
        np.concatenate(m),
        np.concatenate(q),
        residual,
    )


def pack_model(data, classes):
    header, meta, sections, levels, m, q, tail = data
    stm, mt = encode(m, step_context(sections), [256] * 4, STEP_LANES)
    ctx = index_context(sections, m, classes)
    stq, qt = encode(q, ctx, np.repeat(levels, classes), INDEX_LANES)
    info = PREFIX.pack(MAGIC, classes, len(sections), len(stm), len(stq))
    other = zlib.compress(tail, level=9)
    blob = info + meta + stm + stq + other
    return blob, {
        "methods": header["region_policy"],
        "contexts_per_zone": classes,
        "descriptor": len(info) + len(meta),
        "codes": qt,
        "multipliers": mt,
        "residual": {"raw": len(tail), "deflate": len(other)},
        "matrices": len(sections),
        "code_count": len(q),
        "scale_count": len(m),
        "payload_bytes": len(blob),
    }


def exercise():
    rng = np.random.default_rng(1220)
    total = 0
    for n in (1, 51, 128, 129, 513, 65537):
        for size in (1, 8, 256):
            a = rng.integers(0, size, n, dtype=np.uint8)
            c = rng.integers(0, 5, n, dtype=np.uint8)
            if n > 1000:
                a[: n * 3 // 4] = 0
            data, _ = encode(a, c, [size] * 5, 128)
            if not np.array_equal(a, decode(data, c, [size] * 5, 128)):
                raise ArithmeticError("ANS test did not roundtrip")
            for bad in (data[:-2], data + b"\\0\\0"):
                try:
                    decode(bad, c, [size] * 5, 128)
                except ValueError:
                    pass
                else:
                    raise ArithmeticError("Truncated or padded stream accepted")
            total += n
    print("Short blocks, sparse and unbalanced distributions", total, flush=True)


def study_one(tag, name, key):
    root = study(tag)
    ref = root / "packed" / key
    dest = root / "ans" / name
    if dest.exists():
        doc = read(dest / "scores.json")
        if doc["key"] != key or doc["frozen"] != digest(ref / "weights.bin"):
            raise ValueError("Frozen source changed")
        return doc
    data = prepare(ref)
    original = (ref / "weights.bin").read_bytes()
    raw = len(original)
    total = sum(f.stat().st_size for f in ref.iterdir() if f.name != "fixture.json")
    if total != read(root / "dev" / (key + ".json"))["model_bytes"]:
        raise ValueError("Size record mismatch")
    report = {
        "key": key,
        "frozen": digest(ref / "weights.bin"),
        "raw": raw,
        "model_bytes": total,
        "deflate_bytes": len(zlib.compress(original, level=9)),
        "cases": {},
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for count in (1, 4):
            blob, doc = pack_model(data, count)
            file = stage / f"c{count}.ans"
            file.write_bytes(blob)
            t = perf_counter_ns()
            out = recover(file.read_bytes(), data[0])
            dt = perf_counter_ns() - t
            if out != original:
                raise ArithmeticError("Payload changed")
            doc.update(
                model_bytes=total - raw + len(blob),
                decode_ns=dt,
                encoded_sha256=digest(file),
                same_bytes=True,
            )
            report["cases"]["c" + str(count)] = doc
            print(
                name,
                count,
                total,
                doc["model_bytes"],
                round(dt / 1e6, 1),
                "ms",
                flush=True,
            )
        report["best"] = min(
            report["cases"], key=lambda k: report["cases"][k]["payload_bytes"]
        )
        write(stage / "scores.json", report)
        stage.rename(dest)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("m04", "s16", "test"))
    p.add_argument("models", nargs="*")
    args = p.parse_args()
    if args.tag == "test":
        exercise()
    else:
        options = cases(args.tag)
        for name in args.models or options:
            study_one(args.tag, name, options[name])
