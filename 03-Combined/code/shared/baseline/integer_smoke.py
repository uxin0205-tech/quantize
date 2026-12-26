"""Check tensor types during standalone CUDA inference. Deliberately no import of the FP networks."""

import argparse
import json
from pathlib import Path

import torch

from infer import IntegersOnly


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("case")
    args = p.parse_args()
    root = Path("runs") / args.tag
    torch.manual_seed(19)
    if args.tag == "s16":
        from s16_integer import S16

        cls = S16
        shape = (2, 3, 384, 640)
    else:
        from m04_integer import M04

        cls = M04
        shape = (2, 3, 256, 192)
    with IntegersOnly() as guard:
        pixels = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
        net = cls(root / args.case)
        result = net(pixels)
        torch.cuda.synchronize()
    summary = {
        "model": args.tag,
        "pack": args.case,
        "input": shape,
        "torch_ops": guard.ops,
        "types": sorted(guard.types),
        "outputs": {
            k: [str(y.dtype), list(y.shape), y.min().item(), y.max().item()]
            for k, y in result.items()
        },
        "unused": net.unused,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "unused"}, indent=2))
    (root / ("smoke_" + args.case + ".json")).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
