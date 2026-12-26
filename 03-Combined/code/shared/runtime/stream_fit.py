"""Lossless model comparison with explicit costs for all tables and side information."""

import argparse
import hashlib
import json
import math
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bitstorage import load_fields, unpack
from region_layout import REGIONS, read, region, write

from .ans_fit import encode
from .data import digest, study
from .dev import BASE
from .resident_build import OUT
from .stream_decode import (
    ENTRY,
    FILES,
    HEADER,
    INDEX_LANES,
    LENS,
    MAGIC,
    STEP_LANES,
    alphabet_context,
    header_of,
    multiplier_context,
    recover,
    shape_info,
)

# Hold the quantized arrays fixed and change only the entropy model.
OPTIONS = {
    "plain": (1, False, False),
    "zone": (4, False, False),
    "zone16": (16, False, False),
    "local": (4, True, False),
    "fine": (16, True, False),
    "select_zone": (4, False, True),
    "select_local": (4, True, True),
    "select_zone16": (16, False, True),
    "selector": (16, True, True),
}


def sources(tag):
    if tag == "m04":
        return {
            "w8": study(tag) / "packed" / BASE,
            **{
                k: OUT / "m04-strict/weights" / k
                for k in ("w6467", "w5447", "w3338", "w2338", "w2228")
            },
            "w4447": OUT / "m04/weights/small",
            "large3338": study(tag) / "packed/qb0vb_qb0vs_qb0vt_w8",
            "half2228": study(tag) / "routing/packed/rhvb_rhvs_rhvt_w8",
            "pair2228": study(tag) / "routing/packed/lex2_lex2_lex2_w8",
            "levels2228": study(tag) / "levels/packed/mxx2_mxx2_mxx2_w8",
            "switch2228": study(tag) / "switch/packed/kxx2_kxx2_kxx2_w8",
        }
    from .ans_fit import cases

    return {k: study(tag) / "packed" / key for k, key in cases(tag).items()}


def read_model(folder):
    return {f: (folder / f).read_bytes() for f in FILES if (folder / f).is_file()}


def prepare(folder):
    plain = read_model(folder)
    idx = header_of(plain["index.json"])
    vals = load_fields(folder, idx)
    pos = {name: i for i, (name, _, _) in enumerate(idx["arrays"])}
    items = []
    codes = []
    gains = []
    for entry in idx["entries"]:
        z = region(idx["model"], entry)
        if not z:
            continue
        zone = list(REGIONS[idx["model"]]).index(z)
        key = entry["key"]
        field = key + "_codec"
        codec = 8 if field not in vals else int(vals[field].item())
        bits = 2 if codec in (98, 99, 100) else codec % 32
        if codec not in (bits, 32 + bits, 98, 99, 100) or not 2 <= bits <= 8:
            raise ValueError((key, codec))
        q = key + ("_grid" if bits == 8 else "_stream")
        m = key + "_mult"
        items.append((pos[q], pos[m], zone, bits))
        n = math.prod(entry["shape"])
        codes.append(
            vals[q].reshape(-1).view(np.uint8)
            if bits == 8
            else unpack(vals[q], n, bits)
        )
        gains.append(vals[m].reshape(-1).view(np.uint8))
    rows, other = shape_info(idx, items)
    side = {k: vals[k].tobytes() for k in other}
    return plain, items, rows, side, np.concatenate(gains), np.concatenate(codes)


def stream(data, mode):
    plain, items, rows, side, gains, codes = data
    ranks, local, selector = OPTIONS[mode]
    mc, ms = multiplier_context(rows, local)
    qc, qs = alphabet_context(rows, gains, side, ranks, selector)
    stm, md = encode(gains, mc, ms, STEP_LANES)
    stq, qd = encode(codes, qc, qs, INDEX_LANES)
    mi = md["frequencies"]
    qi = qd["frequencies"]
    table = np.frombuffer(plain.get("tables.npz", b""), np.uint8).copy()
    table[2:] -= table[:-2].copy()
    parts = [
        plain["index.json"],
        plain.get("sites.json", b""),
        table.tobytes(),
        b"".join(side.values()),
        stm[:mi] + stq[:qi],
    ]
    entries = b"".join(ENTRY.pack(*r) for r in items)
    aux = zlib.compress(
        LENS.pack(*map(len, parts)) + b"".join(parts) + entries, level=9
    )
    prefix = HEADER.pack(
        MAGIC,
        ranks,
        local,
        selector,
        0,
        len(items),
        len(aux),
        len(stm) - mi,
        len(stq) - qi,
    )
    body = prefix + aux + stm[mi:] + stq[qi:]
    blob = body + hashlib.sha256(body).digest()
    report = {
        "total": len(blob),
        "metadata": len(prefix) + len(aux) + 32,
        "scale_stream": len(stm) - mi,
        "code_stream": len(stq) - qi,
        "settings": list(OPTIONS[mode]),
        "gain_contexts": len(ms),
        "code_contexts": len(qs),
        "uncompressed_frequency_bytes": mi + qi,
    }
    if report["total"] != sum(
        report[k] for k in ("metadata", "scale_stream", "code_stream")
    ):
        raise ValueError("Incomplete model byte count")
    return blob, report


def exercise(blob):
    bad = bytearray(blob)
    bad[len(blob) // 2] ^= 1
    wrong_length = blob[: HEADER.size] + blob[HEADER.size + 1 : -32]
    wrong_length += hashlib.sha256(wrong_length).digest()
    for broken in (b"", blob[:-1], blob + b"0", bad, wrong_length):
        try:
            recover(broken)
        except ValueError:
            continue
        raise ValueError("Accepted invalid compressed bytes")


def identity(src):
    return {key: digest(src / key) for key in FILES if (src / key).is_file()}


def analyse(tag, name, publish):
    folder = sources(tag)[name]
    data = prepare(folder)
    plain = data[0]
    size = sum(map(len, plain.values()))
    best = None
    rows = {}
    for mode in OPTIONS:
        if OPTIONS[mode][2] and not any(r[2] == 2 for r in data[2]):
            continue
        buf, detail = stream(data, mode)
        if recover(buf) != plain:
            raise ValueError("Different restored integer files")
        rows[mode] = detail
        if best is None or len(buf) < len(best[0]):
            best = (buf, mode)
    blob, choice = best
    exercise(blob)
    score = {
        "tag": tag,
        "name": name,
        "source": identity(folder),
        "original": size,
        "choice": choice,
        "bytes": len(blob),
        "rows": rows,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "recipe": {
            f: digest(Path(__file__).with_name(f + ".py"))
            for f in ("stream_fit", "stream_decode", "ans_fit", "ans_decoder")
        },
    }
    if publish:
        root = study(tag) / "stream"
        root.mkdir(parents=True, exist_ok=True)
        out = root / name
        if out.exists():
            if (out / "model.qms").read_bytes() != blob or read(
                out / "score.json"
            ) != score:
                raise ValueError("Changed serialization")
        else:
            with TemporaryDirectory(dir=root) as tmp:
                dest = Path(tmp) / "data"
                dest.mkdir()
                (dest / "model.qms").write_bytes(blob)
                write(dest / "score.json", score)
                dest.rename(out)
    print(
        tag,
        name,
        size,
        choice,
        len(blob),
        json.dumps({k: d["total"] for k, d in rows.items()}),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    p.add_argument("names", nargs="*")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    for name in a.names or list(sources(a.tag)):
        analyse(a.tag, name, not a.dry_run)
