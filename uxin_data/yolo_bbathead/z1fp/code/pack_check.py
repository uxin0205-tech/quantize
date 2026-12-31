"""CPU round trip and per-layer integer evidence for unmodified and calibrated heads."""

import hashlib
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from setup_study import BINS, BRANCHES, OUT, PAIRS, check_anchors, key, read, sha

# isort: split
from audit import inspect
from bitstorage import decode_groups
from experiment_z import head_bank
from final06.pose_bundle import pack_model
from final06.protocol import write
from final06.trim import trim
from head_plan import WIDTH, WORK
from stepwise.diagnostics import load


def differences(bank, raw, new, diag):
    def scale(a):
        return np.where(a < 0, -a.astype(np.int32), 16 * a.astype(np.int32))

    modified = set()
    details = {}
    assert len(diag) in (3, 9)
    for name, d in diag.items():
        k = bank.names[name + ".weight"]
        b = bank.names[name + ".bias"]
        assert bank.owners[k] == bank.owners[b] == "pose"
        modified.update((k, b))
        count = math.prod(bank.entries[k]["shape"])
        x, y = [decode_groups(data[k], count) for data in (raw, new)]
        assert np.array_equal(x["shift"], y["shift"])
        dc = int(np.count_nonzero(x["grid"] != y["grid"]))
        ds = int(np.count_nonzero(scale(x["mult"]) != scale(y["mult"])))
        assert (dc, ds) == (d["changed"], d["changed_steps"])
        details[name] = {
            **d,
            "weights": count,
            "encoded_bias_changed": not same(raw[b], new[b]),
        }
    assert len(modified) == 2 * len(diag) and raw.keys() == new.keys()
    assert all(same(x, new[k]) for k, x in raw.items() if k not in modified)
    return details


def same(a, b):
    return a.keys() == b.keys() and all(
        a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a
    )


def package(bank, named, name, method, bits):
    path = OUT / "capacity" / (name + ".json")
    qms = OUT / "models" / (name + ".qms")
    if not path.is_file():
        with TemporaryDirectory(dir=OUT) as temp:
            full = Path(temp) / "full"
            one = Path(temp) / "one"
            info = bank.export(key(name), full)
            bank.verify_file(key(name), full)
            meta = trim(full, one)
            assert (
                meta["source_sha256"] == info["payload_sha256"]
                and meta["removed_parameters"] == 60909
            )
            measured = inspect(bank, named, one, method, bits)
            blob, _ = pack_model(one)
            qms.parent.mkdir(exist_ok=True)
            staged = Path(temp) / "packed.qms"
            staged.write_bytes(blob)
            staged.replace(qms)
            write(
                path,
                dict(
                    **measured,
                    key=key(name),
                    bank_hashes=info["bank_hashes"],
                    one_class=meta,
                    qms_bytes=len(blob),
                    qms_sha256=hashlib.sha256(blob).hexdigest(),
                ),
            )
    obj = read(path)
    assert obj["qms_sha256"] == sha(qms) and obj["qms_bytes"] == qms.stat().st_size
    assert obj["head_bytes"] * 8 == WIDTH * bits
    assert obj["bank_hashes"] == {
        m: bank.info(m)["sha256"] for m in key(name).split("_")
    }
    return obj


def main():
    check_anchors()
    bank = head_bank()
    named = load(bank)
    if sys.argv[1:] == ["branches"]:
        from branch_z import variants

        variants(bank)
        for name, (full, kind) in BRANCHES.items():
            method, bits, parent = PAIRS[full]
            a = read(OUT / "capacity" / (parent + ".json"))
            b = package(bank, named, name, method, bits)
            assert b["unchanged_sha256"] == a["unchanged_sha256"]
            diag = read(OUT / "bank" / name / "diagnostics.json")
            assert {r["branch"] for r in diag.values()} == {kind} and len(diag) == 3
            checked = differences(
                bank, bank.components(key(parent)), bank.components(key(name)), diag
            )
            write(OUT / "deltas" / (name + ".json"), checked)
            print(name, "branch packed", b["qms_bytes"], flush=True)
        return
    if sys.argv[1:]:
        raise SystemExit("Choose branches or run without arguments")
    common = set()
    for name, (method, bits, base) in PAIRS.items():
        ref = package(bank, named, base, method, bits)
        assert ref == read(WORK / "capacity" / (base + ".json"))
        fit = package(bank, named, name, method, bits)
        common.update([ref["unchanged_sha256"], fit["unchanged_sha256"]])
        assert len(common) == 1
        cfg = bank.info(name)
        assert (
            cfg["bits"] == bits
            and cfg["regions"] == ["pose"]
            and cfg["codebook"] == {"pose": bits}
        )
        r = cfg["recipe"]
        assert r["student"] == key(base) and r["parent_hashes"] == ref["bank_hashes"]
        assert r["rom"] == sha(BINS / "s16-int16.bin")
        diag = read(OUT / "bank" / name / "diagnostics.json")
        detail = differences(
            bank, bank.components(key(base)), bank.components(key(name)), diag
        )
        write(OUT / "deltas" / (name + ".json"), detail)
        print(
            method + str(bits),
            sum(x["changed"] for x in detail.values()),
            "codes",
            fit["qms_bytes"] - ref["qms_bytes"],
            "QMS B",
            flush=True,
        )


if __name__ == "__main__":
    assert __debug__
    main()
