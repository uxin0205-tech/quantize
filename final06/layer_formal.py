"""Independent locked four-zone and selective-training runs, using the original AP protocol."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive.m04_paired import bootstrap

from .layer_plan import HERE, LAYERS, NEW, ONE_CHANGE, TRAINED
from .layer_study import bank_for
from .pose_bundle import fixture, pack_model
from .pose_formal import CROP_IDS, PoseEvaluation
from .protocol import check, read, sha, write
from .runtime import joint_files, stage


def configs(group):
    if group == "bit":
        keys = ONE_CHANGE
        dev = read(LAYERS / "bits.json")
    elif group == "fit":
        lock = read(LAYERS / "locked.json")
        keys = {k: lock["tracks"][k] for k in TRAINED}
        dev = lock["dev"]
    else:
        raise ValueError(group)
    return {
        group + "-" + k: {"key": key, "payload": dev[key]["payload"]}
        for k, key in keys.items()
    }


def build(group):
    root = LAYERS / group
    keys = configs(group)
    write(
        root / "locked.json",
        {"profiles": keys, "reference": sha(HERE / "reference71.json")},
    )
    bank = bank_for(ONE_CHANGE.values())
    files = joint_files("m04-stream", ["w3338"])
    files.pop("models/w3338.qms")
    spec = json.loads(files.pop("fixtures.json"))
    spec.update(default=next(iter(keys)), profiles={}, files={})
    ledger = {}
    for label, config in keys.items():
        with TemporaryDirectory(dir=root) as tmp:
            raw = Path(tmp) / "raw"
            key = config["key"]
            row = bank.export(key, raw)
            bank.verify_file(key, raw)
            if row["payload_sha256"] != config["payload"]:
                raise ValueError("Changed weight")
            data, cost = pack_model(raw)
            files["models/" + label + ".qms"] = data
            checksum = hashlib.sha256(data).hexdigest()
            spec["files"][label] = checksum
            spec["profiles"][label] = {"weight": label, **fixture(raw)}
            ledger[label] = {"raw": row, "allocation": cost, "file_sha256": checksum}
            print(label, key, len(data), flush=True)
    files["fixtures.json"] = json.dumps(spec, indent=2).encode()
    files["README.md"] = (
        files["README.md"].decode().split("可用的 --profile")[0]
        + "這份研究用套件提供 "
        + "、".join(keys)
        + "。各組固定以同一批 104,125 個人框評估。\n"
    ).encode()
    write(root / "encoding.json", ledger)
    print(stage(root / "runtime", files), flush=True)


def run(name):
    group = name.split("-")[0]
    root = LAYERS / group
    ref = read(HERE / "reference71.json")
    lock = read(root / "locked.json")
    if (
        ref["crop_ids"] != CROP_IDS
        or lock["profiles"] != configs(group)
        or lock["reference"] != sha(HERE / "reference71.json")
        or lock["profiles"][name]["payload"]
        != read(root / "encoding.json")[name]["raw"]["payload_sha256"]
    ):
        raise ValueError("Unpaired input or different weights")
    job = PoseEvaluation(root, root / "runtime")
    job.run(name)
    from .ap71 import verify

    row = verify(job.folder(name))
    if row["membership"] != ref["membership"] or row["crop_ids"] != ref["crop_ids"]:
        raise ValueError("Incorrect fixed detections")
    write(root / "audited" / (name + ".json"), row)


def paired(name):
    root = LAYERS / name.split("-")[0]
    row = read(root / "audited" / (name + ".json"))
    (root / "paired_draws").mkdir(exist_ok=True)
    result = bootstrap(name, root)
    if row["membership"] != result["membership"]:
        raise ValueError("Different annotations")


if __name__ == "__main__":
    check()
    action, name = sys.argv[1:]
    if action == "build":
        build(name)
    elif action == "run" and name in NEW:
        run(name)
    elif action == "paired" and name in NEW:
        paired(name)
    else:
        raise ValueError((action, name))
