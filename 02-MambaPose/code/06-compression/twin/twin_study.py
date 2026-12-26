"""Lock and score the preset 4 MB multiplier-pair candidates against the original controls."""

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
from .twin_check import independent
from .twin_codec import TWIN
from .twin_data import CONTROLS, PREVIOUS, ROOT, TwinBank, decoding, labels, source
from .twin_fit import verified
from .twin_snap import check
from .twin_tune import validate
from .two_codec import TWO
from .two_study import audited, read_data, result
from .two_study import verify as verify_parent


class TwinReference(Reference):
    def expected_codec(self, method, zone, fields):
        info = self.bank.info(method)
        if info["bits"] != 2:
            return super().expected_codec(method, zone, fields)
        if fields["alphabet"].tolist() != self.bank.info("same2")["codebook"][zone]:
            raise ValueError("Changed region alphabet")
        tag = int(fields["codec"].item())
        if tag not in (TWIN, TWO):
            raise ValueError("Unexpected pair format")
        return tag


def records(name):
    rows = read_data(
        name,
        [*labels().values(), *CONTROLS.values()]
        if name == "holdout"
        else labels().values(),
        root=ROOT,
        source=source,
        holdout_images=1700,
    )
    if name == "dev":
        for k in CONTROLS.values():
            rows.update(read_data(name, [k], root=source(k)))
    if len(rows) != 18 or len({r["data"]["crop_ids"] for r in rows.values()}) != 1:
        raise ValueError("Different crops")
    return rows


def certify(bank, stage):
    verified(bank)
    if stage != "raw":
        check("half", bank)
    if stage in ("learned", "dev"):
        validate("free", bank)
        check("qh", bank)
    if stage == "dev":
        validate("tied", bank)


def nominate():
    verify_parent()
    bank = TwinBank()
    certify(bank, "dev")
    rows = records("dev")
    if any(r["saturations"] for r in rows.values()):
        raise ValueError("Review state clipping")
    matrix = read(ROOT / "bank/half2/diagnostics.json")
    for name, k in labels().items():
        data = bank.components(k)
        packed = name not in ("same", "half", "qs", "qh")
        for field, meta in matrix.items():
            tag = TWIN if packed and meta["pairs"] else TWO
            if data[field]["codec"].item() != tag:
                raise ValueError("Invalid format assignment")
    files = ["fit", "codebooks_half", "codebooks_qh", "trained_free", "trained_tied"]
    return {
        "models": labels(),
        "controls": CONTROLS,
        "parent": digest(PREVIOUS / "locked.json"),
        "calibration": {f: digest(ROOT / (f + ".json")) for f in files},
        "development": {k: digest(source(k) / "dev" / (k + ".json")) for k in rows},
        "fixtures": {
            k: digest(source(k) / "packed" / k / "fixture.json") for k in rows
        },
        "diagnosis": {
            f.parent.name: digest(f)
            for f in sorted((ROOT / "bank").glob("*/diagnostics.json"))
        },
    }


def freeze():
    if read(ROOT / "finalists.json") != nominate():
        raise ValueError("Changed nominations")
    dev = records("dev")
    data = read(ROOT / "images.json")
    rows = records("holdout")
    if (data["images"], data["excluded_fit"], data["overlap"]) != (
        1700,
        33181,
        0,
    ) or any(
        r["payload_sha256"] != dev[k]["payload_sha256"]
        or r["data"]["crop_ids"] != data["crop_ids"]
        for k, r in rows.items()
    ):
        raise ValueError("Changed holdout or payload")
    return {
        "models": labels(),
        "records": dev,
        "formal_keys": list(labels().values()),
        "images": digest(ROOT / "images.json"),
        "nomination": digest(ROOT / "finalists.json"),
        "holdout": {k: digest(ROOT / "holdout" / (k + ".json")) for k in rows},
    }


def verify():
    doc = read(ROOT / "locked.json")
    if doc != freeze():
        raise ValueError("Lock mismatch")
    return doc


@torch.inference_mode()
def score(stage):
    prepare()
    bank = TwinBank()
    ref = TwinReference(bank)
    if (ROOT / "locked.json").exists():
        raise ValueError("Study locked")
    if stage == "holdout":
        if nominate() != read(ROOT / "finalists.json"):
            raise ValueError("Changed nominations")
        folder = stage
        queue = {**labels(), **CONTROLS}
        samples = Holdout("twin-v1")
    else:
        if (ROOT / "finalists.json").exists():
            raise ValueError("No further development")
        certify(bank, stage)
        folder = "dev"
        size = {"raw": 2, "ptq": 6, "learned": 12, "dev": 14}[stage]
        queue = dict(list(labels().items())[:size])
        samples = Pose()
    for name, k in queue.items():
        path = ROOT / folder / (k + ".json")
        if path.exists():
            continue
        if folder == "dev":
            info = audited(bank, ref, k, root=ROOT, reference_grid=independent)
        else:
            prior = read(source(k) / "dev" / (k + ".json"))
            info = {
                v: prior[v]
                for v in (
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
            raise ValueError("Incomplete integer model")
        with TemporaryDirectory(dir=ROOT) as tmp:
            obs = samples.score(net, Path(tmp))
        receipt(path, {**info, "data": samples.data, **obs})
        print(
            folder,
            name,
            info["model_bytes"],
            round(obs["metrics"]["AP"], 5),
            obs["saturations"],
            flush=True,
        )
        del net
    read_data(folder, queue.values(), root=ROOT, source=source, holdout_images=1700)
    if stage == "dev":
        receipt(ROOT / "finalists.json", nominate())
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
        "stage", choices=("raw", "ptq", "learned", "dev", "holdout", "formal", "verify")
    )
    p.add_argument("--batch", type=int, choices=range(1, 6), default=4)
    a = p.parse_args()
    with decoding():
        if a.stage == "formal":
            formal(a.batch)
        elif a.stage == "verify":
            print(verify()["models"])
        else:
            score(a.stage)
