"""Archive exact QAT integers, cross-check before entropy coding and recheck after unpack."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import torch

from adaptive.comparison_bundle import verified_evidence
from adaptive.stream_decode import recover
from adaptive.stream_fit import prepare, read_model, stream
from infer import IntegersOnly, digest, example, network

from .m04_study import CONTROL, STUDY, hydrated, joint4
from .protocol import PUB, RUN, read, sha, write
from .runtime import archive, joint_files, members, stage, verify_tree


def pack_model(raw):
    data = prepare(raw)
    blob, stats = stream(data, "fine")
    if recover(blob) != read_model(raw):
        raise ValueError("Lossless byte recovery failed")
    return blob, stats


@torch.inference_mode()
def fixture(raw):
    tag, net = network(raw)
    if tag != "m04" or net.unused:
        raise ValueError("Unexpected graph")
    with IntegersOnly() as guard:
        x = example("m04")
        ref = net(x)
        net.counts.zero_()
        net.read = MethodType(joint4, net)
        y = net(x)
    if not guard.ops or any(not torch.equal(y[k], ref[k]) for k in ref):
        raise ValueError("Joint4 changed the fixture")
    counts = net.counts.tolist()
    if any(a for a, _ in counts) or sum(b for _, b in counts) != 847872:
        raise ValueError("Bad integer scan totals")
    return {"mode": "base", "output_sha256": digest(y), "scans": counts}


def profiles():
    start = read(STUDY / "start.json")
    choice = read(STUDY / "decision.json")
    keys = {"parent": start["start"], **choice["methods"], "previous": CONTROL}
    default = next(n for n, k in keys.items() if k == choice["chosen"])
    return keys, default


def build():
    keys, default = profiles()
    bank = hydrated()
    files = joint_files("m04-stream", ["w3338"])
    files.pop("models/w3338.qms")
    original = json.loads(files.pop("fixtures.json"))
    spec = dict(original, default=default, profiles={}, files={})
    encoding = {}
    for name, key in keys.items():
        with TemporaryDirectory(dir=STUDY) as d:
            raw = Path(d) / "raw"
            row = bank.export(key, raw)
            bank.verify_file(key, raw)
            dev = read(STUDY / "dev" / (key + ".json"))
            if dev["payload_sha256"] != row["payload_sha256"]:
                raise ValueError("Development checkpoint mismatch")
            blob, cost = pack_model(raw)
            files["models/" + name + ".qms"] = blob
            spec["files"][name] = hashlib.sha256(blob).hexdigest()
            spec["profiles"][name] = {"weight": name, **fixture(raw)}
            encoding[name] = {
                "raw": row,
                "allocation": cost,
                "file_sha256": spec["files"][name],
            }
            print(name, key, len(blob), flush=True)
    files["fixtures.json"] = json.dumps(spec, indent=2).encode()
    files["README.md"] = (
        files["README.md"].decode().split("可用的 --profile")[0]
        + "可用的 --profile 參數為 "
        + "、".join(keys)
        + "。預設採用開發集選出的 "
        + default
        + "。\n\n"
        + "\n".join("- " + n + " 使用 " + k for n, k in keys.items())
        + "\n"
    ).encode()
    write(STUDY / "encoding.json", encoding)
    print(stage(STUDY / "runtime", files), flush=True)


def publish():
    folder = STUDY / "runtime"
    verify_tree(folder)
    proof = read(STUDY / "machine.json")
    verified_evidence(folder, sha(folder / "SHA256SUMS"), proof)
    meta = read(folder / "fixtures.json")
    keys, default = profiles()
    if meta["default"] != default or set(meta["profiles"]) != set(keys):
        raise ValueError("Changed selected weight")
    files = {k: (folder / k).read_bytes() for k in members(folder) if k != "SHA256SUMS"}
    dest = PUB / "06-m04-qat"
    stage(dest, files)
    result = archive(dest, dest.name)
    result.update(
        default=default,
        kernels=len(proof["machine"]["binaries"]),
        source=sha(RUN / "source.json"),
    )
    write(STUDY / "published.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("build", "publish"))
    (build if p.parse_args().step == "build" else publish)()
