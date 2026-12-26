"""Fit the three trained W3 releases and their strict runtime into 5,000,000 bytes."""

import argparse
import hashlib
import io
import json
import lzma
import statistics
import time
import zlib
from ast import literal_eval
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from region_layout import ROOT as PROJECT
from region_layout import read, write

from . import offset_decode, stream_decode
from .data import digest, study
from .export_profile import select
from .integer_report import audit_summary
from .m04_data import TAG, receipt
from .mirror_stream import DEST
from .oriented_package import NAME as SIGNED
from .profile_delivery import exact, invoke
from .resident_build import OUT
from .resident_measure import real_batch
from .stream_decode import ENTRY, HEADER, LENS
from .stream_package import base

CAP = 5_000_000
TARGET = PROJECT / "deploy/m04-5mb"
WORK = base(TAG) / "five"
NAMES = ("w3338", "large3338", "qa_x")
OPTIONS = {
    "plain": {"delta": False, "order": None, "values": False},
    "lengths": {"order": None, "values": False},
    "position": {"order": "position", "values": False},
    "length": {"order": "length", "values": False},
    "pair": {"values": False},
    "final": {},
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def smaller(meta):
    # Fit a 512 KiB dictionary. The release decoder imposes an 8 MiB memory cap.
    return lzma.compress(
        meta,
        format=lzma.FORMAT_XZ,
        filters=[{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 1 << 19}],
    )


def negative(meta, payload):
    p = LENS.size + sum(LENS.unpack_from(meta)[:3]) + 8192
    damaged = bytearray(offset_decode.reorder(meta, encode=True))
    damaged[p] = 255
    second = bytearray(offset_decode.reorder(meta, encode=True))
    second[p + 1536] = 1
    for wrong in (
        payload[:-1],
        payload + b"!",
        smaller(damaged),
        smaller(second),
        smaller(b"A" * 17),
    ):
        try:
            offset_decode.expand(wrong)
        except ValueError:
            continue
        raise ValueError("Accepted invalid row coding")


def transform(blob):
    source = stream_decode.recover(blob)
    header = list(HEADER.unpack_from(blob))
    aux, m, q = stream_decode.split(blob[HEADER.size : -32], header[6:])
    meta = stream_decode.expand(aux)
    lengths = LENS.unpack_from(meta)
    idx = stream_decode.header_of(source["index.json"])
    rows, fields = stream_decode.shape_info(
        idx, list(ENTRY.iter_unpack(meta[LENS.size + sum(lengths) :]))
    )
    if (
        next(iter(fields)) != "e1_packed"
        or fields["e1_packed"] != 115611
        or len(rows) != 63
        or [b for _, _, b, _, _ in rows].count(3) != 53
    ):
        raise ValueError("Expected a W3 M04 model")
    sizes = {}
    for stage, kw in OPTIONS.items():
        arranged = offset_decode.reorder(meta, encode=True, **kw)
        if offset_decode.reorder(arranged, encode=False, **kw) != meta:
            raise ValueError(("Irreversible order", stage))
        data = smaller(arranged)
        sizes[stage] = {"zlib": len(zlib.compress(arranged, 9)), "xz": len(data)}
    if zlib.compress(meta, 9) != aux or offset_decode.expand(data) != meta:
        raise ValueError("Different original directory")
    negative(meta, data)
    header[0] = b"QMX2"
    header[6] = len(data)
    body = HEADER.pack(*header) + data + m + q
    new = body + hashlib.sha256(body).digest()
    with patch.multiple(stream_decode, MAGIC=b"QMX2", expand=offset_decode.expand):
        if stream_decode.recover(new) != source:
            raise ValueError("Changed model")
    if len(blob) - len(new) != len(aux) - len(data):
        raise ValueError("Altered weight streams")
    return new, {
        "old": len(blob),
        "model_bytes": len(new),
        "original_sha256": sha(blob),
        "payload": idx["payload_sha256"],
        "multiplier_sha256": sha(m),
        "coefficient_sha256": sha(q),
        "streams": len(m) + len(q),
        "directory_sha256": sha(meta),
        "sizes": sizes,
    }


def source_path(label):
    return OUT / (SIGNED if label == "qa_x" else "m04-stream")


def rewrite(src):
    start = src.index("def expand(data):")
    end = src.index("def restore_lookup(table):")
    src = src[:start] + src[end:]
    if src.count("import zlib") != 1 or src.count("QMS2") < 1:
        raise ValueError("Expected original QMS2 decoder")
    return src.replace("import zlib", "from offset_decode import expand").replace(
        "QMS2", "QMX2"
    )


def package(label):
    _, files = select(source_path(label), label)
    key = "models/" + label + ".qms"
    files[key], row = transform(files[key])
    spec = json.loads(files["fixtures.json"])
    spec["files"][label] = sha(files[key])
    files["fixtures.json"] = (
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    files["stream_decode.py"] = rewrite(files["stream_decode.py"].decode()).encode()
    files["offset_decode.py"] = Path(offset_decode.__file__).read_bytes()
    files["README.md"] = (
        files["README.md"]
        .decode()
        .replace(f"{row['old']:,}", f"{row['model_bytes']:,}")
        + "\n此 ZIP 使用 QMX2 目錄與原始整數碼流，請使用包內的 stream_infer.py。"
        "目錄使用 Python 標準函式庫 lzma。含程式 ZIP 上限為 5,000,000 bytes，未計入 Python 和 GPU 環境。\n"
    ).encode()
    files["SHA256SUMS"] = "".join(
        f"{sha(files[k])}  {k}\n" for k in sorted(files) if k != "SHA256SUMS"
    ).encode()
    name = "m04-5mb-" + label
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for k, b in sorted(files.items()):
            item = ZipInfo(name + "/" + k)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(
                item,
                b,
                compress_type=ZIP_STORED if k == key else ZIP_DEFLATED,
                compresslevel=6,
            )
    raw = buf.getvalue()
    if len(raw) > CAP:
        raise ValueError(("Over the deployment budget", label, len(raw)))
    with ZipFile(buf) as z:
        if z.namelist() != [name + "/" + k for k in sorted(files)] or any(
            z.read(name + "/" + k) != v for k, v in files.items()
        ):
            raise ValueError("Different ZIP contents")
    return raw, {
        **row,
        "file": name + ".zip",
        "archive_bytes": len(raw),
        "sha256": sha(raw),
        "manifest": sha(files["SHA256SUMS"]),
        "weight_sha256": sha(files[key]),
    }


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    records = {}
    for label in NAMES:
        raw, row = package(label)
        path = WORK / row["file"]
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("Stale study")
        else:
            with path.open("xb") as f:
                f.write(raw)
        print(label, row["model_bytes"], row["archive_bytes"], flush=True)
        records[label] = row
    receipt(WORK / "model_sizes.json", records)


def compare(label, path, row, pixels):
    raw, expected = package(label)
    if raw != path.read_bytes() or row != expected:
        raise ValueError("Unexpected ZIP")
    with TemporaryDirectory() as t, ZipFile(path) as z:
        z.extractall(t)
        root = Path(t) / path.stem
        proof = Path(t) / "fixture.json"
        invoke(root, "--verify", "--machine", "--report", proof)
        doc = read(proof)
        source = source_path(label)
        old = read(source / "fixtures.json")
        prior = read((DEST if label == "qa_x" else base(TAG)) / "verified.json")
        trial = doc["profiles"][label]
        summary = audit_summary(doc["machine"], True)
        if (
            doc["manifest"] != row["manifest"]
            or doc["graph"]
            or trial["outputs"] != old["profiles"][label]["output_sha256"]
            or trial != prior["profiles"][label]
            or doc["machine"]["binaries"]
            != {k: prior["machine"]["binaries"][k] for k in trial["kernels"]}
        ):
            raise ValueError("Different device program or output")
        a, b = Path(t) / "ref.npz", Path(t) / "out.npz"
        common = ("--input", pixels, "--audit", "--batch", "8", "--out")
        first = invoke(source, "--profile", label, *common, a).splitlines()[0]
        second = invoke(root, "--graph", *common, b).splitlines()[0]
        scans = literal_eval(first.removeprefix("SS2D counts "))
        if (
            first != second
            or len(scans) != 4
            or any(x for x, y in scans)
            or sum(y for x, y in scans) != 847872 * 19
        ):
            raise ValueError("Different recurrence")
        return {
            "fixture": trial,
            "machine": summary,
            "scans": scans,
            "outputs": exact(TAG, a, b, 19),
        }


def validate():
    sizes = read(WORK / "model_sizes.json")
    x, source = real_batch(TAG)
    if (
        source != read(study(TAG) / "strict/verified.json")["real_input_sha256"]
        or len(x) != 11
    ):
        raise ValueError("Wrong sample order")
    x = x.cpu().numpy()
    with TemporaryDirectory() as t:
        path = Path(t) / "rgb.npy"
        np.save(path, np.concatenate([x, x[:8][::-1]]), allow_pickle=False)
        for label, row in sizes.items():
            result = compare(label, WORK / row["file"], row, path)
            receipt(
                WORK / (label + ".json"),
                {"input": digest(path), "row": row, "proof": result},
            )
            print(label, row["archive_bytes"], result["machine"]["kernels"], flush=True)


def publish():
    sizes = read(WORK / "model_sizes.json")
    if set(sizes) != set(NAMES):
        raise ValueError("Missing releases")
    with TemporaryDirectory(dir=TARGET.parent) as t:
        stage = Path(t) / TARGET.name
        stage.mkdir()
        evidence = {}
        for label, row in sizes.items():
            raw, expected = package(label)
            info = read(WORK / (label + ".json"))
            if (
                expected != row
                or info["row"] != row
                or info["proof"]["machine"]["with_fp_opcode"]
            ):
                raise ValueError("Wrong delivery receipt")
            (stage / row["file"]).write_bytes(raw)
            evidence[label] = info
        if len({r["input"] for r in evidence.values()}) != 1:
            raise ValueError("Mismatched examples")
        write(stage / "verified.json", evidence)
        (stage / "SHA256SUMS").write_text(
            "".join(f"{digest(f)}  {f.name}\n" for f in sorted(stage.iterdir()))
        )
        if TARGET.exists():
            if {f.name: digest(f) for f in TARGET.iterdir()} != {
                f.name: digest(f) for f in stage.iterdir()
            }:
                raise ValueError("Existing ZIPs differ")
        else:
            stage.rename(TARGET)


def bench():
    times = {}
    for label in NAMES:
        _, files = select(source_path(label), label)
        original = files["models/" + label + ".qms"]
        aux, _, _ = stream_decode.split(
            original[HEADER.size : -32], HEADER.unpack_from(original)[6:]
        )
        meta = stream_decode.expand(aux)
        with ZipFile(TARGET / f"m04-5mb-{label}.zip") as z:
            packed = z.read(next(k for k in z.namelist() if k.endswith(".qms")))
        xz, _, _ = stream_decode.split(
            packed[HEADER.size : -32], HEADER.unpack_from(packed)[6:]
        )
        tasks = [
            ("original", stream_decode.expand, aux),
            ("new", offset_decode.expand, xz),
        ]
        x = {"original": [], "new": []}
        for i in range(32):
            for name, fn, input_bytes in tasks[:: 1 if i % 2 == 0 else -1]:
                start = time.perf_counter_ns()
                raw = fn(input_bytes)
                elapsed = time.perf_counter_ns() - start
                if raw != meta:
                    raise ValueError("Metadata mismatch")
                if i >= 2:
                    x[name].append(elapsed)
        print(label, [round(statistics.median(v) / 1e6, 3) for v in x.values()])
        times[label] = x
    receipt(PROJECT / "docs/m04-directory-timing.json", times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"build": build, "verify": validate, "publish": publish, "bench": bench}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
