"""Load each compressed model and check every output against its original byte fixture."""

import json
from pathlib import Path

import torch

from infer import IntegersOnly, digest, example, network


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent / "weights"
    for folder in sorted(root.iterdir()):
        record = json.loads((folder / "fixture.json").read_text())
        with IntegersOnly() as guard:
            name, net = network(folder)
            outputs = net(example(name))
            torch.cuda.synchronize()
        if (
            net.unused
            or name != record["model"]
            or digest(outputs) != record["output_sha256"]
            or guard.ops != record["torch_ops"]
            or sorted(guard.types) != record["torch_types"]
            or (
                name == "m04"
                and net.counts.tolist() != record["scan_saturations_updates"]
            )
        ):
            raise ValueError(("Unexpected fixture output", folder.name))
        print("Verified", name, folder.name, guard.ops, sorted(guard.types), flush=True)


if __name__ == "__main__":
    main()
