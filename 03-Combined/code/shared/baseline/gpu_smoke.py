"""Check one Python environment on the actual GPU without loading any model."""

import os
import sys
import tempfile

import torch
import triton
import triton.language as tl


@triton.jit
def int8_dot(a, b, out, size: tl.constexpr):
    i = tl.arange(0, size)
    offsets = i[:, None] * size + i[None, :]
    x = tl.load(a + offsets)
    y = tl.load(b + offsets)
    tl.store(out + offsets, tl.dot(x, y, out_dtype=tl.int32))


def check():
    print(f"Python {sys.executable} | torch {torch.__version__} | "
          f"CUDA {torch.version.cuda} | Triton {triton.__version__}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process. No CPU fallback.")
    device = torch.device("cuda:0")
    print(torch.cuda.get_device_name(device), flush=True)

    with torch.inference_mode():
        size = 64
        cpu_rng = torch.Generator().manual_seed(1219)
        a, b = torch.randint(-127, 128, (2, size, size), dtype=torch.int8, generator=cpu_rng)
        reference = a.int() @ b.int()
        a, b = a.to(device), b.to(device)
        result = torch.empty((size, size), dtype=torch.int32, device=device)
        int8_dot[(1,)](a, b, result, size)
        torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)
        print("PASS Triton INT8 dot -> INT32, 4096 exact results", flush=True)

        mm = torch._int_mm(a, b.t().contiguous().t())
        torch.testing.assert_close(mm.cpu(), reference, rtol=0, atol=0)
        print("PASS PyTorch INT8 matmul -> INT32, 4096 exact results", flush=True)

        image = torch.ones((1, 3, 32, 32), dtype=torch.float32, device=device)
        kernel = torch.ones((8, 3, 3, 3), dtype=torch.float32, device=device)
        conv = torch.nn.functional.conv2d(image, kernel)
        if not conv.is_cuda or not (conv == 27).all().item():
            raise RuntimeError("CUDA convolution returned an unexpected result")
        torch.cuda.synchronize()
        print(f"PASS CUDA convolution | cuDNN {torch.backends.cudnn.version()}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="gpu-smoke-") as cache:
        os.environ["TRITON_CACHE_DIR"] = os.path.join(cache, "triton")
        os.environ["CUDA_CACHE_PATH"] = os.path.join(cache, "cuda")
        check()
