"""Use training-only images to adapt integer detector weights and pose multipliers."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from .method_sweep import MTRAIN, YCOMPACT, M, Y, bank_for, change
from .protocol import BASE, RUN, check, read, sha, write

YFIT = {"equal": "azflat", "gate": "azgate", "rolled": "azroll"}
MFIT = {"vector": "bzv", "spatial": "bzs", "rolled": "bzr"}


def maps(teacher, student, kind):
    """Upweight threshold crossings for scores and accepted detections for coordinates."""
    from integer_ops import ONE

    from .occupancy import distribution

    a, b = [(v[..., 0].float() / ONE).sigmoid() for v in (teacher, student)]
    h, w = a.shape[-2:]
    distance = torch.minimum((a - 0.25).abs(), (b - 0.25).abs())
    crossed = ((a >= 0.25) != (b >= 0.25)).float()
    # Avoid assigning high weight to a large empty, low-confidence background.
    edge = ((-distance / 0.05).exp() + crossed) * torch.maximum(a, b).sqrt()
    relevant = torch.maximum(a, b)
    if kind == "box":
        relevant = relevant.square()
    alpha = 0.70 if kind == "cls" else 0.20
    signal = alpha * distribution(edge) + (1 - alpha) * distribution(relevant)
    focused = 0.2 + 0.8 * signal
    return {
        "equal": torch.ones_like(focused),
        "gate": focused,
        "rolled": focused.roll((h // 2, w // 2), (1, 2)),
    }


def moments(bank, images):
    from adaptive.data import batches_for
    from adaptive.restore import Capture, Moments, layers
    from infer import network
    from integer_ops import ONE

    stats = Moments()
    with TemporaryDirectory(dir=Y) as tmp:
        handles = []
        for k, student in ((BASE, False), (YCOMPACT, True)):
            path = Path(tmp) / k
            record = bank.export(k, path)
            bank.verify_file(k, path)
            if (
                record["payload_sha256"]
                != read(RUN / "s16/dev" / (k + ".json"))["payload_sha256"]
            ):
                raise ValueError("Detector differs from frozen control")
            handles.append(Capture(network(path)[1], student))
        ref, stu = handles
        count = 0
        try:
            for pixels, _, _ in batches_for("person", images):
                truth, inputs = ref(pixels, ("detect",)), stu(pixels, ("detect",))
                for z, name, cls, kind in layers():
                    if z != "detect":
                        continue
                    x, y = inputs[name], truth[name]
                    n, h, w, c = x.shape
                    views = maps(truth[cls], stu.scores[cls], kind)
                    for mode, mass in views.items():
                        if not torch.allclose(
                            mass.mean((1, 2)), torch.ones(n, device=x.device), atol=2e-5
                        ):
                            raise ValueError(
                                "Detector weighting did not conserve per-image mass"
                            )
                        stats.add(
                            (mode, name),
                            x.reshape(-1, c).float() / ONE,
                            y.reshape(-1, y.shape[-1]).float() / ONE,
                            mass / (h * w),
                        )
                count += len(pixels)
        finally:
            for v in handles:
                v.close()
    if count != len(images):
        raise ValueError("Missing training images")
    return stats


@torch.inference_mode()
def yolo():
    from adaptive.data import inputs_manifest
    from adaptive.grids import decode
    from adaptive.restore import bias_of, layers, solve
    from archive import setup_env
    from weight_grid import encode_adaptive

    from .s16_study import score

    setup_env("s16")
    torch.manual_seed(1221)
    bank = bank_for("s16", [BASE, YCOMPACT])
    items, receipt = inputs_manifest(256, 1221)
    recipes = {
        m: {
            "mode": v,
            "parent": YCOMPACT,
            "teacher": BASE,
            "source": sha(Path(__file__)),
            "images": receipt["image_digest"],
            "split": "person",
            "count": len(items["person"]),
            "trust": 0.7,
            "threshold": 0.25,
        }
        for v, m in YFIT.items()
    }
    parts = bank.components(YCOMPACT)
    stats = None
    for mode, method in YFIT.items():
        if not (bank.store / method).exists():
            if stats is None:
                stats = moments(bank, items["person"])
            owned = {k: parts[k] for k, z in bank.owners.items() if z == "detect"}
            audit = {}
            for z, layer, _, _ in layers():
                if z != "detect":
                    continue
                name = "graph.model." + layer
                k = bank.names[name + ".weight"]
                shape = bank.entries[k]["shape"]
                q, s, shift = decode(parts[k], torch.empty(shape, device="cuda"))
                bk, b = bias_of(bank, parts, name + ".bias")
                new, bias, diagnostic = solve(
                    (q * s).reshape(shape),
                    b,
                    q,
                    s,
                    shift,
                    stats.resolve((mode, layer), shape[1]),
                    6,
                    parts[k].get("alphabet"),
                    0.7,
                    False,
                )
                owned[k] = new
                data, _ = encode_adaptive(
                    bias, name + ".bias", "s16", permit_tail=False
                )
                owned[bk] = {u: v for u, v in data.items() if u != "tail"}
                audit[layer] = diagnostic
            if len(audit) != 6:
                raise ValueError("Expected six detector projections")
            bank.save(method, 6, owned, recipes[method], audit, regions=["detect"])
        if bank.info(method)["recipe"] != recipes[method]:
            raise ValueError("Changed detector fit")
        print(mode, method, flush=True)

    keys = {v: change(YCOMPACT, 2, m) for v, m in YFIT.items()}
    trials = [YCOMPACT, *keys.values()]
    views = [score(trials, mirror, bank=bank) for mirror in (False, True)]
    for results in views:
        for k in trials:
            for metric, v in results[YCOMPACT]["metrics"].items():
                if (
                    metric != "person_AP"
                    and abs(v - results[k]["metrics"][metric]) > 1e-6
                ):
                    raise ValueError(("Modified BBAT branch", metric, k))
    ap = {k: [r[k]["metrics"]["person_AP"] for r in views] for k in trials}
    ordered = sorted(trials, key=lambda k: (-min(ap[k]), -sum(ap[k]), k != YCOMPACT, k))
    write(
        Y / "fit.json",
        {
            "methods": keys,
            "AP": ap,
            "order": ordered,
            "recipes": recipes,
            "chosen": ordered[0],
            "data": views[0][BASE]["data"],
        },
    )
    print(ordered, ap, flush=True)


def mamba(mode):
    from adaptive import m04_qat
    from adaptive.m04_data import fit_crops, prepare
    from adaptive.m04_local import teacher

    from .competition import objective
    from .m04_study import score

    prepare()
    torch.manual_seed(1221)
    bank = bank_for("m04", [BASE, MTRAIN])
    crops, info = fit_crops(2048, 1221, True)
    if info["input_sha256"] != read(RUN / "m04/study/training/vector.json")["input"]:
        raise ValueError("Changed crop set")
    ref = teacher(bank, crops)
    with patch.object(m04_qat, "loss", objective(mode)):
        child = m04_qat.optimize(
            bank, MTRAIN, MFIT[mode], "v", 8, torch.cat(crops).cuda(), ref, info, 32
        )
    detail = read(bank.store / child.split("_")[0] / "diagnostics.json")
    if (detail["optimizer_steps"], detail["fit"], detail["check"]) != (392, 1558, 490):
        raise ValueError("Unexpected training budget")
    rows = score(bank, [MTRAIN, child])
    write(
        M / "fit" / (mode + ".json"),
        {
            "key": child,
            "parent": MTRAIN,
            "input": info["input_sha256"],
            "mode": mode,
            "objective": sha(Path(__file__).with_name("competition.py")),
            "AP": {k: r["metrics"]["AP"] for k, r in rows.items()},
            "diagnostics": detail,
        },
    )
    print(mode, child, rows[child]["metrics"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("person", *MFIT))
    a = p.parse_args()
    write(RUN / "source.json", check())
    if a.mode == "person":
        yolo()
    else:
        mamba(a.mode)
