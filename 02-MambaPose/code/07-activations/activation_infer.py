"""Run packed M04 activations with the supplied compact integer weights."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from infer import IntegersOnly, digest, example, load_rgb, network

if __package__:
    from .activation_ranges import apply
    from .packed_activations import install
else:
    from activation_ranges import apply
    from packed_activations import install


def load_model(profile, folder=None):
    root = Path(folder) if folder is not None else Path(__file__).resolve().parent
    records = json.loads((root / "profiles.json").read_text())
    record = records["settings"][profile]
    weights = root / "weights" / "mixed"
    with (weights / "weights.bin").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != records["weights_sha256"]:
            raise ValueError("Wrong activation model")
    tag, net = network(weights)
    if tag != "m04" or net.unused:
        raise ValueError("Expected the complete M04 graph")
    key = record["key"]
    return (apply if "4g" in key else install)(net, key), record


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    profiles = json.loads((root / "profiles.json").read_text())["settings"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(profiles), default="balanced")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    verify = args.verify_all or args.verify
    if verify and (args.input or args.out):
        parser.error("Verification uses the built-in byte fixture")
    if not verify and (
        not args.input or not args.out or args.out.exists() or args.out.suffix != ".npz"
    ):
        parser.error("Provide an input and a new .npz output or use --verify")
    for name in profiles if args.verify_all else [args.profile]:
        with IntegersOnly() if verify or args.audit else nullcontext() as guard:
            model, record = load_model(name, root)
            x = example("m04") if verify else load_rgb(args.input)
            y = model(x)
            torch.cuda.synchronize()
        if {k: v.dtype for k, v in y.items()} != {
            "xy": torch.int16,
            "score": torch.int16,
            "selected": torch.int8,
        }:
            raise TypeError("Invalid output")
        if verify:
            if (
                digest(y) != record["output_sha256"]
                or model.counts.tolist() != record["scans"]
            ):
                raise ValueError(("Integer reproduction failed", name))
            print(
                "Verified",
                name,
                record["key"],
                guard.ops,
                sorted(guard.types),
                flush=True,
            )
        else:
            with args.out.open("xb") as f:
                np.savez(f, **{k: t.contiguous().cpu().numpy() for k, t in y.items()})
            print("Saved", name, record["key"], args.out, model.counts.tolist())
        del model


if __name__ == "__main__":
    main()
