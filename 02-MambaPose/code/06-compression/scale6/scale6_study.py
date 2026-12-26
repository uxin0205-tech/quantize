"""Locked-groups study of four selectors sharing an integer byte with each scale."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from infer import network
from region_dev import Pose
from region_formal import poses
from region_layout import read

from .act_holdout import Holdout
from .audit import Reference
from .data import digest
from .m04_data import TAG, prepare, receipt
from .scale6_check import independent
from .scale6_codec import JOINT, values
from .scale6_data import (
    PARENTS,
    PREVIOUS,
    ROOT,
    ScaleBank,
    before,
    child,
    compressed,
    decoding,
    origin,
)
from .scale6_design import ARCHIVE, SIZES, inherited, jobs, labels, primary
from .scale6_fit import verify_fit
from .scale6_nested import INHERIT, validate
from .two_codec import TWO
from .two_study import audited, read_data, result
from .two_study import verify as previous_lock


class ScaleReference(Reference):
    def expected_codec(self, method, zone, fields):
        info = self.bank.info(method)
        if info["bits"] != 2:
            return super().expected_codec(method, zone, fields)
        if zone != "backbone" or fields["alphabet"].tolist() != info["codebook"][zone]:
            raise ValueError("Invalid backbone codebook")
        if "table" not in info["recipe"]:
            return TWO
        if values(fields["palette"]).tolist() != info["recipe"]["table"]:
            raise ValueError("Multiplier table differs from recipe")
        return JOINT


def check_tuned(size):
    trained = {p: child(p) for p in jobs(size)}
    if read(ROOT / f"tuned_{size}.json") != trained:
        raise ValueError("Wrong training jobs")
    for p in ARCHIVE.keys() & trained.keys():
        if read(ROOT / f"table_{p}.json")["hashes"] != {
            m: digest(ROOT / "bank" / compressed(p, m).split("_")[0] / "ints.npz")
            for m in ARCHIVE[p]
        }:
            raise ValueError("Changed calibration")


def development():
    rows = read_data("dev", labels().values(), root=ROOT)
    for k in PARENTS.values():
        rows.update(read_data("dev", [k], root=origin(k)))
    if len({r["data"]["crop_ids"] for r in rows.values()}) != 1 or len(rows) != 25:
        raise ValueError("Development population changed")
    return rows


def nominations():
    verify_fit()
    previous_lock()
    validate()
    if inherited() != {m: f"{v}_t3_t3_w8" for m, v in INHERIT.items()}:
        raise ValueError("Unexpected nested cases")
    for name in SIZES:
        check_tuned(name)
    rows = development()
    sources = sorted(
        {m for k in labels().values() for m in k.split("_")} - {"t3", "w8"}
    )
    if any(r["saturations"] for r in rows.values()):
        raise ValueError("Check scan saturation")
    return {
        "models": labels(),
        "controls": PARENTS,
        "fit": digest(ROOT / "fit.json"),
        "nested": digest(ROOT / "nested.json"),
        "controls_lock": digest(PREVIOUS / "locked.json"),
        "development": {k: digest(origin(k) / "dev" / (k + ".json")) for k in rows},
        "fixtures": {
            k: digest(origin(k) / "packed" / k / "fixture.json") for k in rows
        },
        "calibrated": {
            m: {
                f: digest(ROOT / "bank" / m / f)
                for f in ("spec.json", "ints.npz", "diagnostics.json")
            }
            for m in sources
        },
    }


def confirm():
    return read_data(
        "holdout",
        [*labels().values(), *PARENTS.values()],
        root=ROOT,
        source=origin,
        holdout_images=1800,
    )


def freeze():
    if read(ROOT / "finalists.json") != nominations():
        raise ValueError("Changed nomination")
    dev = development()
    rows = confirm()
    data = read(ROOT / "images.json")
    if (data["excluded_fit"], data["images"], data["overlap"]) != (
        29781,
        1800,
        0,
    ) or any(
        v["payload_sha256"] != dev[k]["payload_sha256"]
        or v["data"]["crop_ids"] != data["crop_ids"]
        for k, v in rows.items()
    ):
        raise ValueError("Different confirmation cohort")
    return {
        "models": labels(),
        "formal_keys": list(labels().values()),
        "records": dev,
        "images": digest(ROOT / "images.json"),
        "nomination": digest(ROOT / "finalists.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in rows},
    }


def verify():
    lock = read(ROOT / "locked.json")
    if lock != freeze():
        raise ValueError("Different frozen scale models")
    return lock


@torch.inference_mode()
def score(stage):
    if (ROOT / "locked.json").exists():
        raise ValueError("Closed experiment")
    verify_fit()
    prepare()
    torch.manual_seed(1230)
    bank = ScaleBank()
    ref = ScaleReference(bank)
    if stage == "holdout":
        if read(ROOT / "finalists.json") != nominations():
            raise ValueError("Changed nominations")
        queue = {**labels(), **PARENTS}
        folder = "holdout"
        samples = Holdout("scale6-v1")
    else:
        if (ROOT / "finalists.json").exists():
            raise ValueError("No development after nomination")
        folder = "dev"
        queue = before()
        if stage in ("nested", "inherit"):
            validate()
            queue = inherited()
            if stage == "inherit":
                check_tuned("inherit")
                queue.update({k: v for k, v in labels().items() if k.startswith("nf")})
        if stage == "small":
            check_tuned("small")
            queue = {
                k: v for k, v in primary().items() if not k.startswith(("ql", "qr"))
            }
        if stage == "dev":
            validate()
            for case in SIZES:
                check_tuned(case)
            previous_lock()
            queue = labels()
        samples = Pose()
    for label, k in queue.items():
        path = ROOT / folder / (k + ".json")
        if path.exists():
            continue
        if folder == "dev":
            info = audited(bank, ref, k, root=ROOT, reference_grid=independent)
        else:
            prior = read(origin(k) / "dev" / (k + ".json"))
            info = {
                k: prior[k]
                for k in (
                    "model",
                    "key",
                    "policy",
                    "model_bytes",
                    "matrix_mean_bits",
                    "payload_sha256",
                    "bank_hashes",
                )
            }
        tag, net = network(origin(k) / "packed" / k)
        if tag != TAG or net.unused:
            raise ValueError("Graph mismatch")
        with TemporaryDirectory(dir=ROOT) as tmp:
            obs = samples.score(net, Path(tmp))
        receipt(path, {**info, "data": samples.data, **obs})
        print(
            folder,
            label,
            k,
            info["model_bytes"],
            round(obs["metrics"]["AP"], 5),
            obs["saturations"],
            flush=True,
        )
        del net
    read_data(folder, queue.values(), root=ROOT, source=origin, holdout_images=1800)
    if stage == "dev":
        receipt(ROOT / "finalists.json", nominations())
    elif stage == "holdout":
        receipt(ROOT / "locked.json", freeze())


@torch.inference_mode()
def formal(batch):
    keys = verify()["formal_keys"]
    prepare()
    dest = ROOT / "formal"
    dest.mkdir(exist_ok=True)
    todo = [k for k in keys if not (dest / k / "coco").exists()]
    for j in range(0, len(todo), batch):
        with TemporaryDirectory(dir=dest) as tmp:
            poses(todo[j : j + batch], dest, Path(tmp), ROOT)
    for k in keys:
        print(k, result(k, root=ROOT)["scores"]["AP"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "ptq",
            "nested",
            "inherit",
            "small",
            "dev",
            "holdout",
            "formal",
            "verify",
        ),
    )
    p.add_argument("--batch", type=int, choices=range(1, 6), default=4)
    args = p.parse_args()
    with decoding():
        if args.stage == "verify":
            print(verify()["models"])
        elif args.stage == "formal":
            formal(args.batch)
        else:
            score(args.stage)
