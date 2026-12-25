"""Training-only perturbation diagnostics. Mixed graphs here never become exports."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from archive import HERE, collect, fold_norms, model, setup_env


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--layers", action="store_true")
    args = p.parse_args()
    setup_env("s16")
    from metrics import ap, ball, batches, rows_for
    from shared import training

    items = random.Random(214).sample(training(), args.size)
    ref = model("s16")
    quant = model("s16", HERE / "runs/s16" / args.case)
    cache = []
    for group in batches(items, 8):
        pixels = torch.from_numpy(np.stack([record[0] for record in group])).cuda()
        cache.append((pixels.float() / 255, [(g, r) for _, g, r in group]))

    def measured():
        for x, meta in cache:
            output = ref(x, task="detect")["detect"]
            yield output[1]["one2one"]["feats"], output[0].cpu().numpy(), meta

    result = {}

    def score(name):
        rows = list(rows_for(ref.pose_head, measured()))
        vals = [
            ap(rows, "ball")["AP50_95"],
            ball(rows, 0.275)["f1"],
            ap(rows, "bat")["AP50_95"],
        ]
        print(name, *[round(100 * v, 3) for v in vals], flush=True)
        result[name] = vals

    score("reference")
    fold_norms(ref)
    score("fold_exact")
    src = {
        (kind, name): x
        for kind, name, x in collect(quant, "s16")
        if x.numel() and "anchor" not in name and "stride" not in name
    }
    tensors = {
        (kind, name): x for kind, name, x in collect(ref, "s16") if (kind, name) in src
    }
    assert src.keys() == tensors.keys()
    base = {k: x.clone() for k, x in tensors.items()}

    def layer(k):
        return int(k[1].split(".")[2])

    cases = {
        "all": lambda k: True,
        "bias_only": lambda k: k[1].endswith("bias"),
        "kernels_only": lambda k: k[1].endswith("weight"),
        "stem": lambda k: layer(k) < 3,
        "backbone": lambda k: 3 <= layer(k) < 11,
        "neck": lambda k: 11 <= layer(k) < 23,
        "pose": lambda k: "pose_head" in k[1],
        "pose_box": lambda k: "pose_head.one2one_cv2" in k[1],
        "pose_cls": lambda k: "pose_head.one2one_cv3" in k[1],
    }
    if args.layers:
        cases.update(
            {
                str(i): (lambda k, i=i: layer(k) == i)
                for i in sorted(set(map(layer, tensors)))
            }
        )
    for label, keep in cases.items():
        for k, t in tensors.items():
            t.copy_(src[k] if keep(k) else base[k])
        score(label)
    args.out.write_text(
        json.dumps(
            {
                "fields": ["ball_ap", "ball_f1", "bat_ap"],
                "training": args.size,
                "scores": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
