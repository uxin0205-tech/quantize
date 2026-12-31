"""Check integer streams and byte-for-byte QMS round trips on CPU. No GPU access."""

import hashlib
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from plan import (
    BASE,
    ENGINE,
    ORIGIN,
    TERNARY,
    WORK,
    bank_path,
    code,
    digest,
    key,
    read,
    settings,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(ENGINE))
from bitstorage import decode_groups
from experiment import StudyBank
from final06.pose_bundle import pack_model
from final06.protocol import ROOT, write
from final06.trim import trim


def inspect(bank, zone, name):
    fields = bank.data(name)
    width = bank.info(name)["bits"]
    total = layers = length = 0
    counts = np.zeros(256, np.int64)
    for k, z in bank.matrices.items():
        if zone != z:
            continue
        f = fields[k]
        n = math.prod(bank.entries[k]["shape"])
        q = decode_groups(f, n)["grid"].ravel()
        assert q.dtype == np.int8 and len(q) == n and -128 not in q
        assert all(a.dtype in (np.int8, np.int16) for a in f.values())
        if width < 8:
            assert len(f["stream"]) == (n * width + 7) // 8
            length += len(f["stream"])
        else:
            length += q.size
        if width == 3:
            assert int(f["codec"].item()) == 3 and np.isin(q, (-1, 0, 1)).all()
        counts += np.bincount(q.view(np.uint8), minlength=256)
        total += n
        layers += 1
    assert layers == {"backbone": 54, "neck": 42}[zone]
    assert total == int(counts.sum()) == bank.counts[zone]
    assert length == total * width // 8
    if width == 3:
        assert np.count_nonzero(counts) == 3
    return dict(
        layers=layers,
        weights=total,
        stream_bytes=length,
        used_codes=int(np.count_nonzero(counts)),
        zeros=int(counts[0]),
        histogram={
            str(i if i < 128 else i - 256): int(n) for i, n in enumerate(counts) if n
        },
    )


def audit(bank, zone, name):
    config = key(zone, name)
    target = WORK / "capacity" / f"{zone}-{config}.json"
    hashes = {m: bank.info(m)["sha256"] for m in set(config.split("_"))}
    if target.exists():
        assert read(target)["bank_hashes"] == hashes
        return
    check = inspect(bank, zone, name)
    with TemporaryDirectory(dir=WORK) as tmp:
        raw, one = Path(tmp) / "raw", Path(tmp) / "one"
        record = bank.export(config, raw)
        bank.verify_file(config, raw)
        trimmed = trim(raw, one)
        assert trimmed["source_sha256"] == record["payload_sha256"]
        assert trimmed["removed_parameters"] == 60909
        # This packer independently decodes the full stream and compares every byte.
        blob, _ = pack_model(one)
    result = dict(
        key=config,
        bank_hashes=hashes,
        payload=trimmed["sha256"],
        source=record["payload_sha256"],
        raw=trimmed["model_bytes"],
        qms_bytes=len(blob),
        qms_sha256=hashlib.sha256(blob).hexdigest(),
        **check,
    )
    if zone == "backbone" and name.startswith("v"):
        known = ORIGIN / "capacity" / (config[1:] + ".json")
        if known.exists():
            prior = read(known)
            assert prior["qms"] == result["qms_sha256"] and prior["bytes"] == len(blob)
    write(target, result)
    print(
        "Verified",
        config,
        len(blob),
        "bytes",
        check["used_codes"],
        "used codes",
        flush=True,
    )


def main():
    assert __debug__ and ROOT == ENGINE
    bank = StudyBank()
    for zone in BASE:
        ternary = TERNARY if zone == "neck" else ("aware", "trif")
        names = ["w8"] + [
            code(zone, m, b) for m, b in settings(zone) + [(v, 3) for v in ternary]
        ]
        for name in names:
            if name != "w8":
                if not bank_path(name).is_dir():
                    print("Not calibrated yet", name)
                    continue
                assert digest(bank_path(name) / "ints.npz") == bank.info(name)["sha256"]
            audit(bank, zone, name)


if __name__ == "__main__":
    main()
