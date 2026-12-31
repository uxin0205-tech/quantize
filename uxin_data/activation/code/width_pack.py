"""Validate an optional fixed 8-to-7 byte layout on real integer activations.

Values in small groups keep their signed byte. A group of 8 or 16 uses one
or two fixed 56-bit words. Steps are unchanged. This is a bit-level reference,
not a GPU allocator or a hardware speed measurement.
"""

import sys
from collections import defaultdict
from pathlib import Path

import act_plan as p
import act_records as a
import numpy as np
import torch
import width_sweep as w
from variants import unique_sites

PATH = p.WORK / "widths/packing.json"


def pack(q):
    assert q.dtype == torch.int8 and q.shape[-1] % 8 == 0
    v = q.reshape(-1, 8).to(torch.int32) & 127
    offsets = torch.arange(7, dtype=torch.int32, device=q.device)
    # The same fixed wiring handles each group. Lane 0 occupies bits 0..6.
    return ((v[:, :7] >> offsets) | (v[:, 1:] << (7 - offsets))).to(torch.uint8)


def unpack(data, shape):
    assert data.dtype == torch.uint8 and data.shape[-1] == 7
    x = data.to(torch.int32)
    z = torch.zeros_like(x[:, :1])
    offsets = torch.arange(8, dtype=torch.int32, device=x.device)
    v = (
        (torch.cat([x, z], 1) << offsets) | (torch.cat([z, x], 1) >> (8 - offsets))
    ) & 127
    return ((v ^ 64) - 64).to(torch.int8).view(shape)


def self_test():
    rng = np.random.default_rng(1230)
    arr = rng.integers(-63, 64, (10000, 8), dtype=np.int8)
    arr[:127, :] = np.arange(-63, 64, dtype=np.int8)[:, None]
    q = torch.from_numpy(arr)
    code = pack(q)
    reference = np.array(
        [
            list(
                sum((int(x) & 127) << (7 * i) for i, x in enumerate(line)).to_bytes(
                    7, "little"
                )
            )
            for line in arr
        ],
        np.uint8,
    )
    np.testing.assert_array_equal(code.numpy(), reference)
    np.testing.assert_array_equal(unpack(code, q.shape).numpy(), arr)
    print("A7 signed pack reference checked on 10,000 words")


def design():
    return {
        "code": p.sha(Path(__file__)),
        "weights": p.QMS,
        "inputs": p.sha(p.IMAGES),
        "yolo": p.sha(a.target("uniform7")),
        "pose": {k: p.sha(a.dest("uniform7", k)) for k in ("w4s7", "w2s7", "w4n7")},
        "probe": p.sha(p.CODE / "probe.py"),
    }


def wrap(stats):
    encode = stats.compress
    count = defaultdict(int)

    def check(region, key, x, g, kind="input", wide=False):
        q, s = encode(region, key, x, g, kind, wide)
        assert q.dtype == torch.int8 and s.dtype in (torch.int16, torch.int32)
        count["encodings"] += 1
        count["codes"] += q.numel()
        count["step_bytes"] += s.numel() * s.element_size()
        if g < 8:
            count["code_bytes"] += q.numel()
            return q, s
        assert g in (8, 16)
        data = pack(q)
        decoded = unpack(data, q.shape)
        assert torch.equal(decoded, q), (region, key)
        count["packed_codes"] += q.numel()
        count["code_bytes"] += data.numel()
        return decoded, s

    stats.compress = check
    return count


def summary(network, items, counts, n):
    sites = unique_sites(items)
    size = sum(
        r["values"] * ((r["bits"] * r["group"] + 7) // 8) // r["group"] for r in sites
    )
    assert size == counts["code_bytes"] == counts["codes"] - counts["packed_codes"] // 8
    assert all(s["bits"] == 7 for s in sites)
    assert counts["step_bytes"] == sum(
        r["values"] // r["group"] * r["step_bits"] // 8 for r in sites
    )
    assert counts["codes"] == sum(r["values"] for r in sites)
    assert counts["encodings"] == sum(r["calls"] for r in sites)
    return dict(
        network=network,
        units=n,
        sites=len(sites),
        **counts,
        saved_bytes=counts["codes"] - size,
    )


def run():
    from act_ops import install
    from infer import IntegersOnly
    from probe import execute
    from sweep_det import sparse, verify_source
    from sweep_pose import geometry

    self_test()
    images = verify_source()
    ids = []
    observed = []
    with (
        torch.inference_mode(),
        np.load(a.target("uniform7").with_name("raw.npz")) as z,
    ):
        data = {k: z[k] for k in ("detect", "pose")}
        net, stats = install(p.load("s16"), "s16", "uniform7")
        counts = wrap(stats)
        for dim, group in images.items():
            sample = group["samples"][0]
            identity = sample["image_id"]
            ids.append(identity)
            rgb = np.load(p.COCO / "rgb" / (dim + ".npy"), mmap_mode="c")[:1]
            x = torch.from_numpy(rgb).cuda()
            with IntegersOnly() as guard:
                kept = execute(net, x, "s16")
            assert guard.ops > 0
            for k, raw in data.items():
                np.testing.assert_array_equal(
                    sparse(kept[k], np.array([identity]), k), raw[raw[:, 0] == identity]
                )
        assert len(ids) == len(set(ids)) == 28
        observed.append(summary("YOLO", stats.report(), counts, len(ids)))
        del net, stats
        geo, _ = geometry("uniform7")
        selected = np.flatnonzero(np.isin(geo["ids"], ids))
        assert len(selected) == 73
        print("YOLO verified", observed[0], flush=True)
        pixels = np.load(a.crop_dir("uniform7") / "rgb.npy", mmap_mode="c")[selected]
        for mode in ("w4s7", "w2s7", "w4n7"):
            model, stats = w.install(mode[:-1], p.load("m04"), 7)
            counts = wrap(stats)
            with IntegersOnly() as guard:
                parts = [model(x) for x in torch.from_numpy(pixels).cuda().split(16)]
                out = {k: torch.cat([t[k] for t in parts]) for k in parts[0]}
            assert guard.ops > 0
            with np.load(a.dest("uniform7", mode).with_suffix(".npz")) as raw:
                for k, v in out.items():
                    np.testing.assert_array_equal(v.cpu().numpy(), raw[k][selected])
            observed.append(summary(mode, stats.report(), counts, len(selected)))
            print(mode, "verified", observed[-1], flush=True)
            del model, stats
    p.write(
        PATH,
        {
            "design": design(),
            "images": ids,
            "crops": selected.tolist(),
            "checks": observed,
            "retained_rows": {
                k: int(np.isin(v[:, 0], ids).sum()) for k, v in data.items()
            },
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
    else:
        assert sys.argv[1:] in ([], ["worker"])
        p.jobs()
        p.queue(__file__, "width-pack", [PATH], run)
