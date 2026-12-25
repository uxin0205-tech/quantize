"""Exercise interrupted CUDA work, including changed inputs and a short COCO tail."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from region_layout import read

from . import formal_checkpoint as resume
from .resident_measure import real_batch
from .two_data import ROOT, decoding


@torch.inference_mode()
def check():
    source, sha = real_batch("m04")
    batches = [
        source[(torch.arange(32, device=source.device) + i) % len(source)]
        for i in range(8)
    ]
    batches.append(source[:5])
    keys = read(ROOT / "locked.json")["formal_keys"][-4:]
    refs = {}
    with decoding(), TemporaryDirectory() as tmp, patch.object(resume, "CHUNK", 3):
        models = {k: resume.ENTRY("m04", k, ROOT) for k in keys}
        for k, m in models.items():
            refs[k] = [(m(img), m.counts.clone()) for img in batches]
            m.counts.zero_()

        def wrap():
            shared = resume.Input()
            return {
                k: resume.Saved(m, Path(tmp) / k, {"source": sha}, shared, k == keys[0])
                for k, m in models.items()
            }

        def match(nets, data):
            compared = 0
            for i, x in enumerate(data):
                for k, m in nets.items():
                    out = m(x)
                    truth, count = refs[k][i]
                    if not (
                        torch.equal(count, m.counts)
                        and all(torch.equal(out[t], v) for t, v in truth.items())
                    ):
                        raise ValueError(("Inconsistent result", k, i))
                    compared += sum(t.numel() for t in out.values())
            print(
                "checked",
                compared,
                "reserved",
                torch.cuda.max_memory_reserved() // 1024**2,
                "free",
                torch.cuda.mem_get_info()[0] // 1024**2,
                flush=True,
            )

        # Interrupt between complete checkpoints, then discard in-memory state.
        match(wrap(), batches[:5])
        for m in models.values():
            m.counts.zero_()
        match(wrap(), batches)
        for m in models.values():
            m.counts.zero_()
        replay = wrap()[keys[0]]
        replay(batches[0])
        try:
            replay(batches[2])
        except ValueError as exc:
            if "Different input order" not in str(exc):
                raise
            print("rejected reordered crops")
        else:
            raise ValueError("Accepted a different batch")


if __name__ == "__main__":
    check()
