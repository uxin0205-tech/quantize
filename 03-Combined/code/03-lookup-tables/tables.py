"""Benchmark the selected lossless delta tables against the raw integer control."""

import argparse
import gc
import importlib
import sys

import numpy as np
import torch

from adaptive.resident_measure import standalone
from final06.anchored_table import Anchored, compact
from final06.protocol import PUB, SYSTEM, VIDEO, read, sha, write
from final06.runtime import verify_tree
from final06.system_eval import HERE

from .shared import OUT

ROOT = OUT / "02-lut"
MODES = ("raw", "delta", "trim", "both")
MODEL = {"s16": "balanced", "m04": "w6467"}


class Bounded:
    def __init__(self, values, n, start):
        self.values = values
        self.length = n
        self.start = start

    def numel(self):
        return self.length

    def __getitem__(self, i):
        return self.values[(i - self.start).clamp(0, self.values.numel() - 1)]


def size(t):
    if isinstance(t, Bounded):
        return size(t.values)
    if isinstance(t, Anchored):
        return t.base.nbytes + t.delta.nbytes
    return t.nbytes


def reduce_table(t, mode):
    if mode == "raw":
        return t
    choices = [t]
    if mode in ("delta", "both"):
        choices.append(compact(t))
    if mode in ("trim", "both"):
        a = t.cpu().numpy()
        edges = np.flatnonzero(a[1:] != a[:-1])
        lo, hi = (int(edges[0]), int(edges[-1]) + 2) if edges.size else (0, 1)
        if hi - lo < t.numel():
            span = t[lo:hi].clone()
            choices.append(Bounded(span, t.numel(), lo))
            if mode == "both":
                choices.append(Bounded(compact(span), t.numel(), lo))
    return min(choices, key=size)


def replace(net, tag, mode):
    items = (
        {"logistic": net.logistic, "spline": net.spline, **net.tables}
        if tag == "s16"
        else {**net.lut, "scan_nodes": net.sp}
    )
    seen = {}
    records = []
    for key, table in items.items():
        if id(table) in seen:
            if tag == "m04":
                net.lut[key] = seen[id(table)]
            continue
        eligible = (
            key == "logistic"
            if tag == "s16"
            else not key.startswith("order") and key != "scan_nodes" and table.ndim == 1
        )
        alt = table
        if eligible:
            alt = reduce_table(table, mode)
            idx = torch.arange(table.numel(), device=table.device)
            if not torch.equal(alt[idx], table) or alt.numel() != table.numel():
                raise ValueError(("Non-exact table", key))
            if tag == "s16":
                net.logistic = alt
            else:
                net.lut[key] = alt
        seen[id(table)] = alt
        inner = alt.values if isinstance(alt, Bounded) else alt
        records.append(
            {
                "name": key,
                "eligible": eligible,
                "n": table.numel(),
                "raw": table.nbytes,
                "bytes": size(alt),
                "first": alt.start if isinstance(alt, Bounded) else 0,
                "span": inner.numel(),
                "block": 1 << inner.shift if isinstance(inner, Anchored) else 0,
            }
        )
    return records


def inputs(tag, count):
    if tag == "m04":
        d = HERE / "crops/balanced"
        if sha(d / "rgb.npy") != read(d / "proof.json")["rgb"]:
            raise ValueError("Different crops")
        a = np.load(d / "rgb.npy", mmap_mode="r")
        yield from (
            torch.from_numpy(a[i : i + 1].copy()).cuda()
            for i in np.linspace(0, len(a) - 1, count, dtype=int)
        )
    else:
        sys.path.insert(0, str(SYSTEM))
        from run_single_view import rect640_rgb, video_frames

        ids = set(np.linspace(0, 293, count, dtype=int))
        for i, x in video_frames(VIDEO, None):
            if i in ids:
                yield torch.from_numpy(rect640_rgb(x)[0]).cuda()[None]


def sync():
    gc.collect()
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


@torch.inference_mode()
def test(tag, timing):
    modes = ("raw", "delta") if timing else MODES
    if timing:
        from .extension_gate import require_idle

        require_idle()
    root = PUB / ("06-" + tag)
    verify_tree(root)
    label = MODEL[tag]
    spec = read(root / "fixtures.json")
    qms = root / "models" / (spec["profiles"][label]["weight"] + ".qms")
    proof = read(
        HERE
        / ("detections/balanced" if tag == "s16" else "scores/balanced-w6467")
        / "proof.json"
    )
    if proof["qms"] != sha(qms) or proof["with_fp_opcode"]:
        raise ValueError("Wrong release")
    samples = list(inputs(tag, 12))
    if len(samples) != 12:
        raise ValueError("Missing samples")
    result = {
        "qms": sha(qms),
        "qms_bytes": qms.stat().st_size,
        "id": label,
        "sample_count": len(samples),
        "modes": {},
    }
    with standalone(root) as api:
        cli = importlib.import_module("stream_infer")
        expected = None
        for mode in modes:
            net = cli.load_model(label, root)
            before = sync()
            details = replace(net, tag, mode)
            live = sync()
            with api.IntegersOnly():
                values = [api.digest(net(x)) for x in samples]
            if expected is None:
                expected = values
            if expected != values:
                raise ValueError(("Different model output", mode))
            steady = sync()
            torch.cuda.reset_peak_memory_stats()
            for x in samples:
                net(x)
            sync()
            peak = torch.cuda.max_memory_allocated()
            result["modes"][mode] = {
                "payload": sum(r["bytes"] for r in details),
                "extra_header_estimate": 8 * sum(r["eligible"] for r in details)
                if mode != "raw"
                else 0,
                "live_delta_bytes": live - before,
                "steady_allocated": steady,
                "peak_allocated": peak,
                "tables": details,
            }
            print(
                tag,
                mode,
                result["modes"][mode]["payload"],
                live - before,
                steady,
                peak,
                flush=True,
            )
            del net
            sync()
        result["outputs"] = expected
        if timing:
            from time import perf_counter_ns

            selected = read(ROOT / (tag + "-deployment.json"))
            if expected != selected["outputs"] or selected["qms"] != result["qms"]:
                raise ValueError("Different deployment or inputs")
            nets = {}
            for mode in modes:
                net = cli.load_model(label, root)
                replace(net, tag, mode)
                for x in samples:
                    net(x)
                nets[mode] = net
            trials = []
            for run in range(4):
                for mode in modes if run % 2 == 0 else modes[::-1]:
                    require_idle()
                    net = nets[mode]
                    times = []
                    for x in samples * 2:
                        torch.cuda.synchronize()
                        t0 = perf_counter_ns()
                        net(x)
                        torch.cuda.synchronize()
                        times.append((perf_counter_ns() - t0) / 1e6)
                    require_idle()
                    trials.append([run, mode, times])
            result["rounds"] = trials
    write(ROOT / (tag + ("-timing" if timing else "") + ".json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=MODEL)
    p.add_argument("action", choices=["audit", "timing"])
    args = p.parse_args()
    test(args.tag, args.action == "timing")
