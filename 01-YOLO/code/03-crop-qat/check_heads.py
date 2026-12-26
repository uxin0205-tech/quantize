"""Complement empty synthetic fixtures with real B1 frames, without selecting models."""

import importlib
from pathlib import Path

import torch

from adaptive.resident_measure import standalone
from final06.protocol import PUB, read, sha, write
from final06.runtime import verify_tree

from .tables import inputs
from .yolo import ARMS, ROOT, SEEDS, name


@torch.inference_mode()
def check():
    if torch.cuda.mem_get_info()[0] < 20992 * 2**20:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(
        1024 * 2**20 / torch.cuda.mem_get_info()[1]
    )
    samples = list(inputs("s16", 12))
    assert len(samples) == 12
    results = {}
    for label in ["compact", *[name(s, a) for s in SEEDS for a in ARMS]]:
        path = (
            PUB / "06-s16"
            if label == "compact"
            else ROOT / "models" / label / "runtime"
        )
        verify_tree(path)
        with standalone(path) as api:
            model = importlib.import_module("stream_infer").load_model(label, path)
            with api.IntegersOnly():
                predictions = [model(x) for x in samples]
            boxes = torch.cat([p["detect"] for p in predictions], 1).cpu()
            ball = [api.digest(p)["pose"] for p in predictions]
            if label == "compact":
                control = boxes
                reference = ball
            if (
                ball != reference
                or not torch.equal(boxes[..., 4:], control[..., 4:])
                or not boxes.numel()
            ):
                raise ValueError(("Unexpected output change", label))
            movement = (boxes[..., :4].int() - control[..., :4].int()).abs()
            spec = read(path / "fixtures.json")
            qms = sha(path / "models" / (spec["profiles"][label]["weight"] + ".qms"))
            results[label] = {
                "qms": qms,
                "rows": boxes.shape[1],
                "changed": int(movement.any(-1).sum()),
                "mean_edge_change_px": movement.float().mean().item() / 16,
                "outputs": [api.digest(p) for p in predictions],
            }
            print(label, boxes.shape[1], results[label]["changed"], flush=True)
            del predictions, model
    write(
        ROOT / "real-inputs.json",
        {
            "results": results,
            "frames": 12,
            "source": sha(Path(__file__)),
            "peak_reserved": torch.cuda.max_memory_reserved(),
        },
    )


if __name__ == "__main__":
    check()
