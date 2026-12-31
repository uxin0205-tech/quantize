"""Compare aligned convolution matrices before and after S16 quantization on CPU."""

import math
import sys
from collections import Counter

import numpy as np
import torch
from integer_ops import Origin, fixed
from pack_model import fold_norms
from region_layout import REGIONS, region
from study import FP, FULL, MODELS, PLAN, SYSTEM, WORK, read, sha, write


def totals(values):
    n = sum(v["weights"] for v in values)
    sse = math.fsum(v["sse"] for v in values)
    energy = math.fsum(v["energy"] for v in values)
    return dict(
        weights=n,
        mae=math.fsum(v["absolute"] for v in values) / n,
        rmse=math.sqrt(sse / n),
        rel_l2_pct=100 * math.sqrt(sse / energy),
        max_error=max(v["peak"] for v in values),
        nonidentical=sum(v["changed"] for v in values),
        zeros=sum(v["zeros"] for v in values),
        grid_bytes=sum(v["grid_bytes"] for v in values),
    )


@torch.no_grad()
def main():
    sys.path.insert(0, str(SYSTEM / "yolo_part"))
    from compact import load_compact
    from p5_s16.person import install_person

    torch.set_num_threads(2)
    net = load_compact(FP, device="cpu").eval().requires_grad_(False)
    source = sum(p.numel() for p in net.parameters())
    assert source == 19891680 and {p.dtype for p in net.parameters()} == {torch.float32}
    ref = read(MODELS / FULL / "index.json")
    assert fold_norms(net) == ref["folded_bn"]
    folded = sum(p.numel() for p in net.parameters())
    install_person(net)
    original = {k: p.detach().numpy() for k, p in net.named_parameters()}
    assert folded - sum(p.size for p in original.values()) == 60909
    # In the inference graph the two attention blocks use cached tables.
    # Exclude their training-only source tensors from the aligned payload.
    excluded = set(original) - {e["name"] for e in ref["entries"]}
    assert len(excluded) == 6 and all(
        k.endswith((".affine.table_x", ".affine.table_y", ".affine.coefficients"))
        for k in excluded
    )
    assert sum(original[k].size for k in excluded) == 1024
    for k in excluded:
        del original[k]
    total = sum(p.size for p in original.values())
    assert total == 19803059
    layers = {e["name"]: region("s16", e) for e in ref["entries"] if region("s16", e)}
    assert {k: tuple(p.shape) for k, p in original.items()} == {
        e["name"]: tuple(e["shape"]) for e in ref["entries"] if e["kind"] == "parameter"
    }
    counts = Counter()
    zeros = Counter()
    for k, zone in layers.items():
        counts[zone] += original[k].size
        zeros[zone] += int(np.count_nonzero(original[k] == 0))
    plan = read(PLAN)
    assert sha(FP) == plan["fp32"]
    stats = dict(
        fp32=dict(
            source_parameters=source,
            checkpoint_bytes=FP.stat().st_size,
            folded=folded,
            matched_parameters=total,
            matched_bytes=4 * total,
            weights=sum(counts.values()),
            per_region=dict(counts),
            zeros=dict(zeros),
            layers=len(layers),
        ),
        models={},
    )
    print(stats["fp32"], flush=True)
    # Each of the four regions uses its own IDs. Do not merge identically named
    # methods between different regions, e.g. Backbone and Ball & Bat LSQ6.
    cache = {}
    for key, item in plan["models"].items():
        folder = MODELS / key
        assert sha(folder / "weights.bin") == item["trimmed_sha256"]
        index = read(folder / "index.json")
        assert index["entries"] == ref["entries"]
        policy = index["region_policy"]
        src = Origin(folder, "s16")
        sizes = Counter()
        for label, dtype, shape in index["arrays"]:
            prefix = label.split("_", 1)[0]
            sizes[prefix] += np.dtype(dtype).itemsize * math.prod(shape)
        assert sum(sizes.values()) == (folder / "weights.bin").stat().st_size
        ids = {e["name"]: e["key"] for e in index["entries"]}
        byzone = {}
        for z in REGIONS["s16"]:
            cachekey = (z, policy[z])
            if cachekey not in cache:
                values = []
                for name, zone in layers.items():
                    if zone != z:
                        continue
                    data, shape = src.raw[name]
                    w, f = fixed(data, shape)
                    a = original[name].astype(np.float64)
                    b = np.ldexp(w.astype(np.float64), -f)
                    diff = np.abs(b - a)
                    values.append(
                        dict(
                            weights=a.size,
                            changed=int(np.count_nonzero(diff)),
                            zeros=int(np.count_nonzero(w == 0)),
                            absolute=float(diff.sum()),
                            sse=float(np.square(diff).sum()),
                            peak=float(diff.max()),
                            energy=float(np.square(a).sum()),
                            grid_bytes=int(sizes[ids[name]]),
                        )
                    )
                cache[cachekey] = values
            byzone[z] = cache[cachekey]
        summary = totals(sum(byzone.values(), []))
        assert summary["weights"] == sum(counts.values())
        raw = (folder / "weights.bin").stat().st_size
        stats["models"][key] = dict(
            **summary,
            payload_bytes=raw,
            qms_bytes=item["qms_bytes"],
            zones={z: totals(v) for z, v in byzone.items()},
        )
    write(WORK / "weights.json", stats)
    print("Aligned weight analysis complete", len(stats["models"]))


if __name__ == "__main__":
    main()
