"""Check every compressed mirror weight file with the standalone M04 runtime."""

import json
from pathlib import Path

import torch

from infer import IntegersOnly, digest, example, network


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent / "weights"
    for folder in sorted(root.iterdir()):
        info = json.loads((folder / "fixture.json").read_text())
        with IntegersOnly() as trace:
            tag, net = network(folder)
            output = net(example(tag))
            torch.cuda.synchronize()
        if (
            tag != "m04"
            or net.unused
            or digest(output) != info["output_sha256"]
            or net.counts.tolist() != info["scan_saturations_updates"]
            or sorted(trace.types) != info["torch_types"]
            or trace.ops != info["torch_ops"]
        ):
            raise ValueError(("Unexpected integer output", folder.name))
        print("Verified", folder.name, info["region_policy"], trace.ops, flush=True)


if __name__ == "__main__":
    main()
