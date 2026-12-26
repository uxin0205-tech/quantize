"""Measure realistic activation dynamic range and relative error on training images."""

import json
import sys

import torch

from activation_eval import group_width, qdq
from archive import HERE, model, setup_env
from calibrate import measure


@torch.inference_mode()
def main(tag, case):
    setup_env(tag)
    net = model(tag, HERE / "runs" / tag / case)
    samples, meta = measure(net, tag, 96)
    summary = {}
    for key, x in samples.items():
        width = group_width(x.shape[-1], 16 if tag == "m04" else 8)
        y = qdq(x, "token", 1, width)
        err = (y - x).norm() / x.norm().clamp_min(1e-12)
        summary[key] = {
            "rms": x.square().mean().sqrt().item(),
            "absmax": x.abs().max().item(),
            "rel_error": err.item(),
            "channels": x.shape[1],
            "width": width,
        }
    p = HERE / "runs" / tag / f"ranges_{case}.json"
    p.write_text(json.dumps({"training": meta, "samples": summary}, indent=2))
    for k, v in sorted(summary.items(), key=lambda z: -z[1]["rel_error"])[:8]:
        print(k, v, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
