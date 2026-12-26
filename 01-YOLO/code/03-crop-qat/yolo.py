"""Fixed-codebook QAT for the three person-box projections only. No validation images in fitting."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from final06.method_sweep import YCOMPACT, bank_for, change
from final06.protocol import BASE, read, sha, write
from final06.system_eval import HERE

from .shared import OUT

ROOT = OUT / "03-crop"
ARMS = ("equal", "crop", "shuffle")
SEEDS = (1221, 1222, 1223)
LAYERS = [f"23.detect_head.one2one_cv2.{i}.2" for i in range(3)]
N = 256
EPOCHS = 8
FEATURES = ROOT / "box.npz"


def name(seed, arm):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError("Unknown arm")
    return f"roi{seed}{arm[0]}"


def bank_at():
    bank = bank_for("s16", [BASE, YCOMPACT])
    bank.root = ROOT
    bank.store = ROOT / "bank"
    bank.store.mkdir(parents=True, exist_ok=True)
    return bank


def integer(x, q, m, bias, shift):
    return ((x.long() @ q.long().T) * (m.long() * 16) + bias.long()) >> shift


@torch.inference_mode()
def capture():
    from adaptive.data import batches_for, inputs_manifest
    from adaptive.restore import Capture
    from archive import setup_env
    from final06.system_pose import save
    from infer import network

    setup_env("s16")
    torch.manual_seed(1221)
    bank = bank_at()
    items, receipt = inputs_manifest(N, 1221)
    data = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        handles = []
        for key, is_student in [(BASE, False), (YCOMPACT, True)]:
            folder = Path(tmp) / key
            row = bank.export(key, folder)
            bank.verify_file(key, folder)
            if (
                row["payload_sha256"]
                != read(HERE.parent / "s16/dev" / (key + ".json"))["payload_sha256"]
            ):
                raise ValueError("Changed calibration weights")
            handles.append(Capture(network(folder)[1], is_student))
        teacher, student = handles
        saved = {}

        def track(k, x):
            value = student.call(k, x)
            if k in LAYERS:
                saved[k] = value
            return value

        student.net.linear = track
        for pixels, _, _ in batches_for("person", items["person"]):
            ref = teacher(pixels, ("detect",))
            acts = student(pixels, ("detect",))
            for i, k in enumerate(LAYERS):
                cls = k.replace("cv2.", "cv3.")
                top = torch.maximum(
                    ref[cls][..., 0], student.scores[cls][..., 0]
                ).flatten(1)
                conf, idx = top.topk(12, dim=1)
                batch = torch.arange(len(pixels), device=idx.device)[:, None]
                for col, value in [("x", acts[k]), ("y", ref[k]), ("base", saved[k])]:
                    data.setdefault(col + str(i), []).append(
                        value.flatten(1, 2)[batch, idx].cpu()
                    )
                data.setdefault("score" + str(i), []).append(conf.cpu())
        tensors = {k: torch.cat(v) for k, v in data.items()}
        for i, k in enumerate(LAYERS):
            op = student.net.layers[k]
            if op.q.shape != (4, 64) or op.shift != 18 or (op.mul <= 0).any():
                raise ValueError("Expected T6 output layout")
            t = str(i)
            for key, v in [("q", op.q), ("m", op.mul), ("bias", op.bias)]:
                tensors[key + t] = v.cpu()
            if tensors["x" + t].shape != (N, 12, 64) or not torch.equal(
                integer(
                    tensors["x" + t],
                    tensors["q" + t],
                    tensors["m" + t],
                    tensors["bias" + t],
                    18,
                ),
                tensors["base" + t],
            ):
                raise ValueError("Integer projection differs from CUDA")
        for h in handles:
            h.close()
    save(FEATURES, {k: v.numpy() for k, v in tensors.items()})
    write(
        ROOT / "box.json",
        {
            "features": sha(FEATURES),
            "images": receipt["image_digest"],
            "count": N,
            "parent": YCOMPACT,
            "teacher": BASE,
            "source": sha(Path(__file__)),
        },
    )


def fit_layer(t, parts, alpha, seed, arm, stride):
    from integer_ops import ONE

    x, target = t["x"].float(), t["y"].float() / ONE
    q0, m0 = t["q"].float(), t["m"].float()
    q = torch.nn.Parameter(q0.clone())
    m = torch.nn.Parameter(m0.clone())
    if not np.array_equal(parts["mult"].reshape(-1), m0.numpy().reshape(-1)):
        raise ValueError("Step mismatch")
    weight = (t["score"].float() / ONE).sigmoid().square()
    weight = weight / weight.sum(1, keepdim=True).clamp_min(0.01)
    width, height = (target[..., :2] + target[..., 2:]).unbind(-1)
    # Gain of a 192 x 256, 1.25-padded COCO crop per proposal. Units are grid cells.
    gain = 1 / (1.25 * torch.maximum(width / 192, height / 256).clamp_min(1 / 192))
    gain = gain.clamp(max=96)
    if arm == "equal":
        gain = torch.ones_like(gain)
    if arm == "shuffle":
        gain = gain.roll(N // 2, 0)
    gain = gain / ((gain * weight).sum() / weight.sum()).clamp_min(0.001)
    opt = torch.optim.Adam([q, m], lr=0.095)
    rng = torch.Generator().manual_seed(seed)

    def forward(idx):
        nearest = alpha[(q.detach()[..., None] - alpha).abs().argmin(-1)]
        code = q + (nearest - q).detach()
        step = m + (m.round().clamp(1, 127) - m).detach()
        hard = integer(t["x"][idx], nearest, step.round(), t["bias"], 18)
        soft = (x[idx] @ code.T) * step * 2**-14
        return (hard.float() + (soft - soft.detach())) / ONE

    full = torch.arange(N)
    if not torch.equal(forward(full).detach() * ONE, t["base"].float()):
        raise ValueError("Initial output drift")
    curve = []
    for epoch in range(EPOCHS):
        for idx in torch.randperm(N, generator=rng).split(16):
            pred = forward(idx)
            residual = (pred - target[idx]) * gain[idx, :, None]
            loss = (
                torch.nn.functional.smooth_l1_loss(
                    residual, torch.zeros_like(residual), beta=0.1, reduction="none"
                ).mean(-1)
                * weight[idx]
            ).sum() / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                m.clamp_(1, 127)
                q.clamp_(float(alpha.min()), float(alpha.max()))
        curve.append(float(loss.detach()))
    if not np.isfinite(curve).all():
        raise ValueError("Nonfinite optimization")
    q1 = alpha[(q.detach()[..., None] - alpha).abs().argmin(-1)].to(torch.int8)
    m1 = m.detach().round().to(torch.int8)
    from adaptive.grids import encode

    fields = encode(q1, m1, 14, q1.view(4, 64, 1, 1), 6, parts["alphabet"])
    return fields, {
        "stride": stride,
        "code_changes": int((q1 != q0).sum()),
        "scale_changes": int((m1 != m0).sum()),
        "steps": N // 16 * EPOCHS,
        "last_batch_loss": curve,
    }


def train(seed, arm):
    torch.set_num_threads(2)
    bank = bank_at()
    ref = read(ROOT / "box.json")
    if ref["features"] != sha(FEATURES) or ref["source"] != sha(Path(__file__)):
        raise ValueError("Unexpected features")
    raw = bank.components(YCOMPACT)
    owned = {k: raw[k] for k, z in bank.owners.items() if z == "detect"}
    diag = {}
    with np.load(FEATURES) as data:
        for i, layer in enumerate(LAYERS):
            key = bank.names["graph.model." + layer + ".weight"]
            fields = raw[key]
            arrays = {
                k: torch.from_numpy(data[k + str(i)])
                for k in ("x", "y", "base", "bias", "q", "m", "score")
            }
            alpha = torch.from_numpy(fields["alphabet"]).float()
            owned[key], diag[layer] = fit_layer(
                arrays, fields, alpha, seed, arm, 8 << i
            )
    exp = name(seed, arm)
    recipe = dict(ref, seed=seed, arm=arm, epochs=EPOCHS, lr=0.095)
    if not (bank.store / exp).exists():
        bank.save(exp, 6, owned, recipe, diag, regions=["detect"])
    if bank.info(exp)["recipe"] != recipe:
        raise ValueError("Different fit")
    key = change(YCOMPACT, 2, exp)
    fields = bank.components(key)
    from final06.extension_ball import BASELINE

    allowed = {bank.names["graph.model." + layer + ".weight"] for layer in LAYERS}
    if fields.keys() != raw.keys():
        raise ValueError("Unintended parameter membership")
    for k in fields.keys() - allowed:
        if fields[k].keys() != raw[k].keys() or any(
            not np.array_equal(v, raw[k][f]) for f, v in fields[k].items()
        ):
            raise ValueError("Unintended parameter change")
    write(
        ROOT / "fits" / (exp + ".json"),
        {
            "method": exp,
            "key": key,
            "recipe": recipe,
            "history": diag,
            "control_ball_scores": sha(BASELINE),
            "bank": bank.info(exp)["sha256"],
        },
    )


def run(action, seed, arm):
    model = name(seed, arm)
    folder = ROOT / "models" / model
    if action == "train":
        return train(seed, arm)
    row = read(ROOT / "fits" / (model + ".json"))
    if action == "pack":
        from final06.method_package import export_model

        bank = bank_at()
        if row["bank"] != bank.info(model)["sha256"]:
            raise ValueError("Changed model")
        return export_model(model, "s16", row["key"], bank, folder)
    if action == "detect":
        from final06.system_detect import run as detect

        return detect(model, bundle=folder)
    if action == "crops":
        from final06.system_eval import prepare

        return prepare(model)
    if action == "score":
        from final06.system_pose import run as pose

        return pose(model, "w6467")
    raise ValueError(action)


if __name__ == "__main__":
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    p = argparse.ArgumentParser()
    p.add_argument(
        "task", choices=["capture", "train", "pack", "detect", "crops", "score"]
    )
    p.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    p.add_argument("arm", choices=ARMS, nargs="?")
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.task == "capture":
        capture()
    else:
        run(a.task, a.seed, a.arm)
