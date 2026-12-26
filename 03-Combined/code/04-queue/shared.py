"""Bound PyTorch allocations for a single approved experiment, preserving the original entry point."""

import argparse
import json
import os
import runpy
import sys
import time

from final06.protocol import RUN, write

OUT = RUN / "thesis/review"
MIB = 1 << 20
CAP = 3072
RESERVE = 16384


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument(
        "module",
        choices=[
            "final06.extension_ball",
            "final06.coordinate_train",
            "final06.extension_pose",
            "research06.tables",
            "research06.yolo",
        ],
    )
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    if not a.job.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid job")
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    import torch

    torch.set_num_threads(2)
    limit = 2048 if a.job == "roi-capture" else CAP
    free, total = torch.cuda.mem_get_info(0)
    if (
        free < (RESERVE + CAP + 1536) * MIB
        or torch.cuda.memory.get_allocator_backend() != "native"
    ):
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(limit * MIB / total, 0)
    start = time.monotonic()
    data = {
        "job": a.job,
        "module": a.module,
        "arguments": a.args,
        "cap_MiB": limit,
        "before_MiB": free // MIB,
    }
    sys.argv = [a.module, *a.args]
    try:
        runpy.run_module(a.module, run_name="__main__")
        torch.cuda.synchronize()
        data["ok"] = True
    except BaseException as exc:
        data.update(ok=False, error=type(exc).__name__)
        raise
    finally:
        data.update(
            elapsed_s=time.monotonic() - start,
            max_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
            max_reserved_MiB=torch.cuda.max_memory_reserved() / MIB,
        )
        print(json.dumps(data), flush=True)
        write(OUT / "memory" / (a.job + ".json"), data, mutable=True)


if __name__ == "__main__":
    main()
