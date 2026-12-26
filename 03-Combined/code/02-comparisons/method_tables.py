"""One table family at a time, without changing trained weights or lookup indices."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import torch

from .anchored_table import Anchored, compact
from .method_sweep import LAB, M0, YCOMPACT, bank_for
from .protocol import RUN, check, original, read, write


def reduce8(t):
    """Integer affine 256-level sensitivity test. Restore the original operator units."""
    lo, hi = int(t.min()), int(t.max())
    span = hi - lo
    if span <= 255:
        return t
    q = ((((t.long() - lo) * 255 + span // 2) // span) - 128).char()
    restored = lo + ((q.int() + 128) * span + 127) // 255
    return restored.to(t.dtype)


def family(tag, k):
    if tag == "s16":
        if k in ("spline", "logistic"):
            return k
        return "exp" if k.endswith("endpoint_table") else "fixed"
    if k.startswith("order"):
        return "fixed"
    if k == "scan_nodes":
        return "scan"
    if k == "exp":
        return "attention"
    if "transformer" in k:
        return "transformer"
    if ".op.act" in k:
        return "ss2d"
    if "backbone" in k:
        return "backbone"
    if k == "score_sigmoid":
        return "score"
    return "readout"


def inventory(tag, tables):
    stats = {}
    for name, t in tables.items():
        key = str(next(k for k, v in tables.items() if t is v))
        if key in stats:
            stats[key]["sites"].append(name)
            continue
        eligible = (
            name == "logistic" if tag == "s16" else t.ndim == 1 and name != "scan_nodes"
        )
        pack = compact(t) if eligible else t
        info = {
            "sites": [name],
            "dtype": str(t.dtype),
            "n": t.numel(),
            "min": int(t.min()),
            "max": int(t.max()),
            "bytes": t.nbytes,
            "after": t.nbytes,
            "max_error_8": int((reduce8(t).int() - t.int()).abs().max()),
        }
        if isinstance(pack, Anchored):
            info.update(
                after=pack.delta.nbytes + pack.base.nbytes,
                block=1 << pack.shift,
                bases=pack.base.numel(),
                residuals=pack.delta.numel(),
            )
        stats[key] = info
    return stats


def prepare(tag, d):
    if tag == "s16":
        from adaptive.data import CrossDomain
        from archive import setup_env

        from .s16_study import reduced

        setup_env(tag)
        torch.manual_seed(1221)
        net, _, _ = reduced(bank_for(tag, [YCOMPACT]), YCOMPACT, d)
        ref = read(RUN / "s16/dev" / (YCOMPACT + ".json"))
        return (
            net,
            CrossDomain(),
            ref,
            {**net.tables, "spline": net.spline, "logistic": net.logistic},
        )
    from adaptive.m04_data import prepare as initialize
    from infer import network
    from region_dev import Pose

    from .pose_reader import read as joint4

    initialize()
    torch.manual_seed(1220)
    _, net = network(original(tag) / "packed" / M0)
    net.read = MethodType(joint4, net)
    data = Pose()
    data.batches = [
        (x, labels[j : j + len(x)])
        for pixels, labels in data.batches
        for j, x in enumerate_chunks(pixels)
    ]
    return (
        net,
        data,
        read(original(tag) / "dev" / (M0 + ".json")),
        {**net.lut, "scan_nodes": net.sp},
    )


def enumerate_chunks(pixels):
    for j in range(0, len(pixels), 16):
        yield j, pixels[j : j + 16]


@torch.inference_mode()
def run(tag):
    root = LAB / tag
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as d:
        net, data, ref, originals = prepare(tag, Path(d))
    if ref["data"] != data.data or net.unused:
        raise ValueError("Development set or graph differs")
    stats = inventory(tag, originals)
    groups = sorted({family(tag, k) for k in originals} - {"fixed"})
    results = {}
    for option in ["int16", *groups, "all8"]:
        path = root / "tables" / (option + ".json")
        if path.exists():
            results[option] = read(path)
            if (
                results[option]["weights"] != ref["payload_sha256"]
                or results[option]["data"] != data.data
            ):
                raise ValueError("Table comparison changed")
            continue
        chosen = [
            k
            for k in originals
            if family(tag, k) != "fixed" and option in ("all8", family(tag, k))
        ]
        modified = {k: reduce8(v) if k in chosen else v for k, v in originals.items()}
        if tag == "s16":
            net.spline = modified.pop("spline")
            net.logistic = modified.pop("logistic")
            net.tables = modified
        else:
            net.sp = modified.pop("scan_nodes")
            net.lut = modified
            net.counts.zero_()
        with TemporaryDirectory(dir=root) as temp:
            result = data.score(net, Path(temp))
        if (
            tag == "m04"
            and sum(v[1] for v in result["scans"]) != 847872 * data.data["crops"]
        ):
            raise ValueError("Missing scans")
        if option == "int16" and any(
            abs(result["metrics"][k] - v) > 1e-6 for k, v in ref["metrics"].items()
        ):
            raise ValueError("Original LUTs did not reproduce")
        out = {
            "weights": ref["payload_sha256"],
            "data": data.data,
            "sites": chosen,
            "metrics": result["metrics"],
            "saturations": result.get("saturations", 0),
            "delta": {k: result["metrics"][k] - v for k, v in ref["metrics"].items()},
        }
        write(path, out)
        results[option] = out
        print(tag, option, out["delta"], "saturations", out["saturations"], flush=True)
    write(
        root / "tables.json",
        {
            "model": ref["key"],
            "tables": stats,
            "results": results,
            "resident_before": sum(v["bytes"] for v in stats.values()),
            "resident_after": sum(v["after"] for v in stats.values()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("s16", "m04"))
    write(RUN / "source.json", check())
    run(p.parse_args().tag)
