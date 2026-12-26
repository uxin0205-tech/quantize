"""Run a packaged S16 or M04 on RGB bytes. Does not load the training graph."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class IntegersOnly(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = 0
        self.types = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.ops += 1
        for x in tree_leaves((result, args, kwargs)):
            if torch.is_tensor(x):
                self.types.add(str(x.dtype))
                if x.is_floating_point() or x.is_complex():
                    raise TypeError(f"Floating tensor at {func}: {x.dtype}")
        return result


def network(folder):
    folder = Path(folder)
    name = json.loads((folder / "index.json").read_text())["model"]
    if name == "s16":
        from s16_integer import S16

        return name, S16(folder)
    if name == "m04":
        from m04_integer import M04

        return name, M04(folder)
    raise ValueError("Expected s16 or m04")


def example(tag):
    h, w = (384, 640) if tag == "s16" else (256, 192)
    j = torch.arange(3 * h * w, dtype=torch.int32, device="cuda")
    return ((j * 37 + (j // w) * 19 + (j >> 8)) & 255).byte().reshape(1, 3, h, w)


def digest(y):
    return {
        k: hashlib.sha256(v.contiguous().cpu().numpy().tobytes()).hexdigest()
        for k, v in y.items()
    }


def load_rgb(path):
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
        if a.ndim == 3:
            a = a[None]
        if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1] != 3 or not all(a.shape):
            raise ValueError("Expected CHW or NCHW RGB uint8 pixels")
    else:
        import cv2

        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Cannot decode input image")
        a = frame[:, :, ::-1].transpose(2, 0, 1)[None].copy()
    return torch.from_numpy(a).cuda()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = Path(__file__).resolve().parent / "weights"
    default_name = (
        "balanced" if (weights / "balanced/index.json").is_file() else "mixed"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=weights / default_name,
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input image at network resolution or RGB byte CHW/NCHW .npy",
    )
    parser.add_argument(
        "--out", type=Path, help="New .npz output, all arrays are integer"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check packaged inference against the provided integer fixture",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Reject floating tensors in dispatched PyTorch operations",
    )
    args = parser.parse_args()
    if args.verify:
        if args.input or args.out:
            parser.error("Verification uses the built-in byte fixture")
    elif (
        not args.input or not args.out or args.out.suffix != ".npz" or args.out.exists()
    ):
        parser.error("Choose --verify or supply --input and a new --out output.npz")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required")
    checked = args.audit or args.verify
    with IntegersOnly() if checked else nullcontext() as guard:
        tag, net = network(args.weights)
        pixels = example(tag) if args.verify else load_rgb(args.input)
        result = net(pixels)
        torch.cuda.synchronize()
    if not all(v.dtype in (torch.int8, torch.int16) for v in result.values()):
        raise TypeError("Unexpected output format")
    if args.verify:
        info = json.loads((args.weights / "fixture.json").read_text())
        if digest(result) != info["output_sha256"]:
            raise ValueError("Integer fixture mismatch")
        print("Verified", tag, "on", torch.cuda.get_device_name())
    else:
        with args.out.open("xb") as f:
            np.savez(f, **{k: v.cpu().numpy() for k, v in result.items()})
        print("Wrote", args.out)
    print({k: [str(v.dtype), list(v.shape)] for k, v in result.items()})
    if checked:
        print("Torch operations", guard.ops, "observed types", sorted(guard.types))
    if tag == "m04":
        print("Saturations and updates", net.counts.tolist())


if __name__ == "__main__":
    main()
