"""Run one four-region M04 model with the specified operands and saved features."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from infer import IntegersOnly, digest, example, load_rgb, network

if __package__:
    from .narrow_m04 import Narrow
    from .packed_activations import install
else:
    from narrow_m04 import Narrow
    from packed_activations import install


def load_model(profile, folder=None, observe_input=None, observe_feature=None):
    root = Path(folder) if folder is not None else Path(__file__).resolve().parent
    doc = json.loads((root / "profiles.json").read_text())
    row = doc["settings"][profile]
    weights = root / "weights" / row["weight"]
    with (weights / "weights.bin").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["weights"]:
            raise ValueError("Wrong weights")
    tag, net = network(weights)
    if tag != "m04" or net.unused:
        raise ValueError("Incomplete model")
    install(net, row["inputs"], observe_input)
    if row["features"]:
        net = Narrow(net, row["features"], observe_feature)
    return net, row


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    doc = json.loads((root / "profiles.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=tuple(doc["settings"]), default="w5447_both"
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    verify = args.verify_all or args.verify
    if verify and (args.input or args.out):
        parser.error("Verification uses the built-in byte fixture")
    if not verify and (
        not args.input or not args.out or args.out.suffix != ".npz" or args.out.exists()
    ):
        parser.error("Provide an input and a new .npz output or use --verify")
    for name in doc["settings"] if args.verify_all else (args.profile,):
        with IntegersOnly() if verify or args.audit else nullcontext() as guard:
            model, row = load_model(name, root)
            x = example("m04") if verify else load_rgb(args.input)
            y = model(x)
            torch.cuda.synchronize()
        if {k: v.dtype for k, v in y.items()} != {
            "xy": torch.int16,
            "selected": torch.int8,
            "score": torch.int16,
        }:
            raise TypeError("Wrong output format")
        if int(model.counts[:, 0].sum()):
            raise OverflowError("SS2D state saturated")
        if verify:
            if (
                digest(y) != row["output_sha256"]
                or model.counts.tolist() != row["scans"]
            ):
                raise ValueError(("Verification failed", name))
            print("Verified", name, guard.ops, sorted(guard.types), flush=True)
        else:
            with args.out.open("xb") as f:
                np.savez(f, **{k: v.contiguous().cpu().numpy() for k, v in y.items()})
            print("Saved", name, args.out, model.counts.tolist())
        del model


if __name__ == "__main__":
    main()
