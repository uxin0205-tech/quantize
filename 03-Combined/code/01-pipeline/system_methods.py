"""Repackage four archived 4/4/4/8 baselines for the official Joint4 decoder."""

import csv
import hashlib
import json

from .pose_bundle import fixture, pack_model
from .protocol import ROOT, SOURCE, original, read, sha, write
from .runtime import joint_files, stage, verify_tree
from .system_eval import HERE

KEYS = {
    "uniform4": "w4_w4_w4_w8",
    "lsq4": "lsq4_lsq4_lsq4_w8",
    "table4": "t4_t4_t4_w8",
    "feature4": "f4_f4_f4_w8",
}


def build():
    folder = HERE / "methods"
    files = joint_files("m04-stream", ["w8"])
    files.pop("models/w8.qms")
    spec = json.loads(files.pop("fixtures.json"))
    spec.update(default="feature4", files={}, profiles={})
    with (ROOT / "docs/m04-adaptive-formal.csv").open(encoding="utf-8-sig") as f:
        ledger = {v["key"]: v for v in csv.DictReader(f)}
    info = {}
    for name, key in KEYS.items():
        raw = original("m04") / "packed" / key
        index = read(raw / "index.json")
        record = ledger[key]
        if not (
            record["payload_sha256"]
            == index["payload_sha256"]
            == sha(raw / "weights.bin")
            and index["release_or_addon_sha256"] == SOURCE["m04"][1]
            and list(index["region_policy"].values()) == key.split("_")
            and record["bits"] == "4/4/4/8"
        ):
            raise ValueError(("Unmatched archived control", name))
        blob, _ = pack_model(raw)
        files["models/" + name + ".qms"] = blob
        spec["files"][name] = hashlib.sha256(blob).hexdigest()
        spec["profiles"][name] = {"weight": name, **fixture(raw)}
        info[name] = {
            "key": key,
            "qms": spec["files"][name],
            "raw": record["payload_sha256"],
            "model_bytes": int(record["model_bytes"]),
        }
    files["fixtures.json"] = json.dumps(spec, indent=2).encode()
    files["README.md"] = (
        files["README.md"].decode().split("可用的 --profile")[0].encode()
        + (
            "用 --profile 指定 uniform4、lsq4、table4 或 feature4。四組權重位元都是 4／4／4／8。\n"
        ).encode()
    )
    stage(folder / "runtime", files)
    verify_tree(folder / "runtime")
    write(folder / "models.json", info)


if __name__ == "__main__":
    build()
