"""Run a standalone small-integer feature profile with packed weights."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from infer import IntegersOnly, digest, example, load_rgb, network


def load_model(profile, folder=None):
    root = Path(folder) if folder is not None else Path(__file__).resolve().parent
    book = json.loads((root / "profiles.json").read_text())
    data = book["settings"][profile]
    weights = root / "weights" / "compact"
    with (weights / "weights.ans").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != book["weight_sha256"]:
            raise ValueError("Wrong model data")
    tag, net = network(weights)
    if tag != book["model"] or net.unused:
        raise ValueError("Model mismatch")
    if data["key"] == "compact":
        return net, data
    if tag == "m04":
        from narrow_m04 import Narrow
    else:
        raise ValueError("Unknown model")
    return Narrow(net, data["key"]), data


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    doc = json.loads((root / "profiles.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=tuple(doc["settings"]), default="switch")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--verify-all", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    verify = args.verify or args.verify_all
    if verify and (args.input or args.out):
        p.error("Verification uses the built-in fixture")
    if not verify and (
        not args.input or not args.out or args.out.suffix != ".npz" or args.out.exists()
    ):
        p.error("Provide --input and a new --out .npz file or use --verify")
    for name in doc["settings"] if args.verify_all else (args.profile,):
        with IntegersOnly() if args.audit or verify else nullcontext() as guard:
            model, row = load_model(name, root)
            rgb = example(doc["model"]) if verify else load_rgb(args.input)
            y = model(rgb)
            torch.cuda.synchronize()
        if {k: str(v.dtype) for k, v in y.items()} != row["output_types"]:
            raise TypeError("Unexpected output format")
        if verify:
            if (
                digest(y) != row["output_sha256"]
                or model.counts.tolist() != row["scans"]
            ):
                raise ValueError(("Verification failed", name))
            print(
                "Verified", name, row["key"], guard.ops, sorted(guard.types), flush=True
            )
        else:
            with args.out.open("xb") as f:
                np.savez(f, **{k: v.contiguous().cpu().numpy() for k, v in y.items()})
            print("Saved", name, args.out, flush=True)
        del model


if __name__ == "__main__":
    main()
