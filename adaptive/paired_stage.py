"""Run new paired-scale experiments against previously frozen reference models."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from infer import network
from region_formal import poses
from region_layout import read

from .m04_data import TAG, prepare, receipt
from .twin_check import independent
from .two_study import audited, read_data, result


def records(split, models, *, source, root, count):
    if split == "dev":
        data = {}
        for key in models.values():
            data.update(read_data(split, [key], root=source(key)))
    else:
        data = read_data(
            split, models.values(), root=root, source=source, holdout_images=count
        )
    if (
        len(data) != len(models)
        or len({r["data"]["crop_ids"] for r in data.values()}) != 1
    ):
        raise ValueError("Mismatched cohorts")
    return data


@torch.inference_mode()
def assess(bank, ref, cohort, todo, folder, *, root, source, count):
    for name, k in todo.items():
        path = root / folder / (k + ".json")
        if path.exists():
            continue
        if folder == "dev":
            info = audited(bank, ref, k, root=root, reference_grid=independent)
        else:
            prior = read(source(k) / "dev" / (k + ".json"))
            info = {
                f: prior[f]
                for f in (
                    "model",
                    "key",
                    "policy",
                    "model_bytes",
                    "matrix_mean_bits",
                    "payload_sha256",
                    "bank_hashes",
                )
            }
        tag, net = network(source(k) / "packed" / k)
        if tag != TAG or net.unused:
            raise ValueError("Incomplete model")
        with TemporaryDirectory(dir=root) as tmp:
            obs = cohort.score(net, Path(tmp))
        receipt(path, {**info, "data": cohort.data, **obs})
        print(
            folder,
            name,
            info["model_bytes"],
            round(obs["metrics"]["AP"], 5),
            obs["saturations"],
            flush=True,
        )
        del net
    read_data(folder, todo.values(), root=root, source=source, holdout_images=count)


@torch.inference_mode()
def formal(keys, batch, root):
    prepare()
    dest = root / "formal"
    dest.mkdir(exist_ok=True)
    pending = [k for k in keys if not (dest / k / "coco").exists()]
    for j in range(0, len(pending), batch):
        with TemporaryDirectory(dir=dest) as tmp:
            poses(pending[j : j + batch], dest, Path(tmp), root)
    for k in keys:
        print(k, result(k, root=root)["scores"]["AP"])
