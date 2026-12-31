"""Read back the Ball & Bat Head and verify each losslessly compressed package, on CPU."""

import hashlib
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from head_plan import (
    CASES,
    CONTROL,
    ENGINE,
    LAYERS,
    WIDTH,
    WORK,
    ZONE,
    check_anchors,
    key,
    read,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(ENGINE))
from adaptive.storage import blocks
from bitstorage import TABLE_TAG, decode_groups, load_fields
from final06.pose_bundle import pack_model
from final06.protocol import write
from final06.trim import trim
from fit_head import HeadBank
from integer_ops import fixed
from stepwise.diagnostics import load
from weight_grid import span


def inspect(bank, named, folder, method, bits):
    index = read(folder / "index.json")
    data = blocks(load_fields(folder, index))
    hist = np.zeros(256, dtype=np.int64)
    layers = []
    size = 0
    fixed_hash = hashlib.sha256()
    for entry in index["entries"]:
        k, n, shape = entry["key"], entry["name"], entry["shape"]
        assert all(a.dtype in (np.int8, np.int16) for a in data[k].values())
        # Shared buffers and stride metadata do not have a trainable region.
        if bank.owners.get(k) != ZONE:
            for label, v in sorted(data[k].items()):
                fixed_hash.update((k + "_" + label).encode())
                fixed_hash.update(v.tobytes())
            continue
        if k not in bank.matrices:
            continue
        fields = data[k]
        count = math.prod(shape)
        codec = int(fields["codec"].item()) if "codec" in fields else 8
        assert codec == (TABLE_TAG + bits if method == "N" else bits)
        encoded = fields["stream"] if bits < 8 else fields["grid"]
        assert encoded.nbytes == count * bits // 8
        size += encoded.nbytes
        q = decode_groups(fields, count)
        grid = q["grid"]
        hist += np.bincount(grid.ravel().view(np.uint8), minlength=256)
        nums, shift = fixed(q, shape)
        rec = np.ldexp(nums.astype(np.float64), -shift)
        src = named[n].detach()
        d = span(src, n, "s16")
        w = src.numpy().astype(np.float64)
        branch = n.split("pose_head.one2one_")[1].split(".")[0]
        category = {
            "cv2": "box",
            "cv3": "class",
            "cv4": "keypoints",
            "cv4_kpts": "keypoints",
        }[branch]
        assert list(w.shape) == shape
        mag = np.abs(w.reshape(-1, d))
        small = int((mag < mag.max(1, keepdims=True).clip(min=1e-30) / 8).sum())
        erased = int(
            (
                np.any(w.reshape(len(w), -1) != 0, 1)
                & ~np.any(rec.reshape(len(w), -1) != 0, 1)
            ).sum()
        )
        sse = float(((w - rec) ** 2).sum())
        norm = float((w**2).sum())
        layers.append(
            {
                "layer": n,
                "branch": category,
                "weights": count,
                "small": small,
                "energy": norm,
                "sse": sse,
                "relative_rmse": math.sqrt(sse / norm),
                "erased_channels": erased,
            }
        )
    assert (
        len(layers) == LAYERS
        and sum(r["weights"] for r in layers) == WIDTH == hist.sum()
    )
    assert size * 8 == bits * WIDTH
    histogram = {
        str(i - 256 if i >= 128 else i): int(v) for i, v in enumerate(hist) if v
    }
    if bits == 3:
        assert set(histogram) == {"-1", "0", "1"}
    return {
        "unchanged_sha256": fixed_hash.hexdigest(),
        "histogram": histogram,
        "head_bytes": size,
        "median_layer_rmse_pct": 100
        * float(np.median([r["relative_rmse"] for r in layers])),
        "layers": layers,
    }


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    anchor = check_anchors()
    bank = HeadBank()
    named = load(bank)
    assert bank.counts[ZONE] == WIDTH
    constant = None
    for name, (method, bits) in CASES.items():
        target = WORK / "capacity" / (name + ".json")
        cfg = key(name)
        if not target.exists():
            with TemporaryDirectory(dir=WORK) as tmp:
                full = Path(tmp) / "full"
                one = Path(tmp) / "one"
                record = bank.export(cfg, full)
                bank.verify_file(cfg, full)
                meta = trim(full, one)
                assert (
                    meta["source_sha256"] == record["payload_sha256"]
                    and meta["removed_parameters"] == 60909
                )
                head = inspect(bank, named, one, method, bits)
                blob, _ = pack_model(one)
            write(
                target,
                dict(
                    **head,
                    key=cfg,
                    bank_hashes=record["bank_hashes"],
                    one_class=meta,
                    qms_bytes=len(blob),
                    qms_sha256=hashlib.sha256(blob).hexdigest(),
                ),
            )
        row = read(target)
        assert row["key"] == cfg and row["bank_hashes"] == {
            p: bank.info(p)["sha256"] for p in cfg.split("_")
        }
        if name == CONTROL:
            assert (
                row["qms_sha256"] == anchor["qms_sha256"]
                and row["qms_bytes"] == anchor["qms_bytes"]
            )
            constant = row["unchanged_sha256"]
        assert row["unchanged_sha256"] == constant
        print("Verified", name, row["qms_bytes"], row["head_bytes"], flush=True)


if __name__ == "__main__":
    main()
