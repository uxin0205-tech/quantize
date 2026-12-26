"""Evaluate the locked M04 packed activations using the same COCO boxes as A8."""

import argparse
import contextlib
import hashlib
import io
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from region_formal import load
from region_layout import read, write

from .act_choose import verify
from .act_range import TARGET
from .act_range import meta as range_meta
from .act_range import verify as verify_range
from .act_study import BASE, ROOT, all_regions, reference
from .activation_ranges import apply as install_range
from .data import digest, study
from .m04_data import TAG, prepare
from .packed_activations import install


def equivalent(key):
    # These two neutral settings reproduce all 78 output tensors under an
    # independent check and reproduce the corresponding development scores.
    for mode in ("std4", "peak4"):
        if key == all_regions(mode + "g16s0"):
            return all_regions(mode)
    return key


def apply_input(net, key, observer=None):
    return (install_range if "4g" in key else install)(net, key, observer)


def record_for(key):
    if "4g" in key:
        return range_meta()[0], digest(TARGET / "locked.json")
    return reference()[0], digest(ROOT / "locked.json")


def factorial():
    return {
        (family, s, r): equivalent(
            all_regions(f"{family}4g16s{s}" + ("r" if r else ""))
        )
        for family, s, r in product(("std", "peak"), (0, 2), (False, True))
    }


def registered():
    primary = verify()["formal"]
    extra = verify_range()["formal"]
    return list(
        dict.fromkeys(
            [*primary, *(equivalent(k) for k in extra), *factorial().values()]
        )
    )


def directory(key):
    if key == BASE:
        return study(TAG) / "formal" / reference()[0]["key"] / "coco"
    return ROOT / "formal" / key / "coco"


def check(key):
    folder = directory(key)
    doc = read(folder / "scores.json")
    meta, decision = record_for(key)
    data = doc["results"]
    if (
        doc["model"] != TAG
        or doc["split"] != "val"
        or doc["payload_sha256"] != meta["weights"]
        or (data["images"], data["crops"]) != (5000, 104125)
        or sum(q[1] for q in data["scan_saturations_updates"]) != 104125 * 847872
        or not (folder / "integer.matches.npz").is_file()
    ):
        raise ValueError(("Incomplete COCO data", key))
    if key != BASE and (
        doc["identity"] != meta
        or doc["activation"] != key
        or doc["lock"] != decision
        or doc["matches"] != digest(folder / "integer.matches.npz")
    ):
        raise ValueError(("Changed activation evaluation", key))
    return doc


def evaluate(cases, tmp):
    meta, _ = reference()
    nets = {k: apply_input(load(TAG, meta["key"], study(TAG)), k) for k in cases}
    evaluate_models(nets, tmp, record_for, directory, check)


def evaluate_models(nets, tmp, identify, destination, validate):
    """Score different integer networks on one immutable COCO batch stream."""
    from compare import inputs, to_samples
    from research.float_evaluation import build_metric

    loader, coco, expected = inputs("val")
    metrics = {}
    for k in nets:
        (tmp / k).mkdir()
        metrics[k] = build_metric(coco, loader.dataset.metainfo, tmp / k / "integer")
    ids = []
    for batchno, batch in enumerate(loader):
        samples = [s.cpu().to_dict() for s in batch["data_samples"]]
        ids.extend(int(s["id"]) for s in samples)
        rgb = torch.stack(batch["inputs"]).cuda().flip(1)
        for k, net in nets.items():
            pred = net(rgb)
            if (pred["xy"].dtype, pred["score"].dtype, pred["selected"].dtype) != (
                torch.int16,
                torch.int16,
                torch.int8,
            ):
                raise TypeError("Output format")
            xy = pred["xy"].float().cpu().numpy() / 128
            score = pred["score"].float().cpu().numpy() / 32768
            metrics[k].process(None, list(to_samples(samples, xy, score)))
        if batchno % 200 == 0:
            print(
                len(ids),
                "fixed boxes per activation",
                [int(net.counts[:, 0].sum()) for net in nets.values()],
                flush=True,
            )
    if len(ids) != 104125 or sorted(ids) != expected or len(coco.imgs) != 5000:
        raise ValueError("Incomplete COCO split")
    for k, m in metrics.items():
        with contextlib.redirect_stdout(io.StringIO()):
            scores = m.compute_metrics(m.results)
        meta, lock = identify(k)
        report = {
            "model": TAG,
            "split": "val",
            "identity": meta,
            "payload_sha256": meta["weights"],
            "activation": k,
            "lock": lock,
            "crop_ids": hashlib.sha256(
                "\n".join(str(i) for i in ids).encode()
            ).hexdigest(),
            "matches": digest(tmp / k / "integer.matches.npz"),
            "results": {
                "crops": len(ids),
                "images": len(coco.imgs),
                "scores": {n: float(v) * 100 for n, v in scores.items()},
                "scan_saturations_updates": nets[k].counts.tolist(),
            },
        }
        write(tmp / k / "scores.json", report)
        final = destination(k)
        final.parent.mkdir(exist_ok=True, parents=True)
        (tmp / k).rename(final)
        validate(k)
        print(k, report["results"]["scores"]["AP"], flush=True)


@torch.inference_mode()
def main(batch, primary_only):
    keys = verify()["formal"] if primary_only else registered()
    from .m04_data import receipt

    if not primary_only:
        receipt(
            ROOT / "registered.json",
            {
                "cases": keys,
                "identity": range_meta()[0],
                "primary": digest(ROOT / "locked.json"),
                "ranged": digest(TARGET / "locked.json"),
            },
        )
    prepare()
    missing = []
    for k in keys:
        if directory(k).exists():
            check(k)
        elif k == BASE:
            raise ValueError("Complete the main A8 compact model first")
        else:
            missing.append(k)
    for i in range(0, len(missing), batch):
        group = missing[i : i + batch]
        print("Evaluating", group, flush=True)
        with TemporaryDirectory(dir=ROOT) as tmp:
            evaluate(group, Path(tmp))
    if len({check(k)["crop_ids"] for k in keys if k != BASE}) != 1:
        raise ValueError("Unequal COCO crop sequence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--primary-only", action="store_true")
    a = parser.parse_args()
    main(a.batch, a.primary_only)
