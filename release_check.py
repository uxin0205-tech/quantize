"""Test packed artifacts against the original in-memory integer grids on CUDA."""

import argparse
import json
from pathlib import Path

import torch

from infer import IntegersOnly, digest, example, network


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("s16", "m04"))
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    root = Path("runs") / args.tag
    for name in args.cases:
        folder = root / ("packed_" + name)
        with IntegersOnly() as audit:
            tag, candidate = network(folder)
            if tag != args.tag or candidate.unused:
                raise ValueError("Unexpected model or unused tensors")
            x = example(tag)
            packed = candidate(x)
            torch.cuda.synchronize()
        label, raw = network(root / name)
        ref = raw(x)
        if label != tag or set(packed) != set(ref):
            raise ValueError(name)
        for k in packed:
            if packed[k].dtype != ref[k].dtype or not torch.equal(packed[k], ref[k]):
                raise ValueError(f"Serializing {name} changed {k}")
        record = {
            "model": tag,
            "input_shape": list(x.shape),
            "output_sha256": digest(ref),
            "output_types": {k: str(v.dtype) for k, v in packed.items()},
            "torch_ops": audit.ops,
            "torch_types": sorted(audit.types),
        }
        if tag == "m04":
            record["scan_saturations_updates"] = candidate.counts.tolist()
            if candidate.counts[:, 0].any():
                raise ValueError("The example saturated the state")
        (folder / "fixture.json").write_text(json.dumps(record, indent=2))
        print(
            "Exact packed replay",
            name,
            record["torch_ops"],
            record["torch_types"],
            flush=True,
        )


if __name__ == "__main__":
    main()
