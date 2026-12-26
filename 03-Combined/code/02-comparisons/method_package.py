"""Build one audited inference bundle per candidate and run the official B1 stages."""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from .method_plan import LAB, MPROFILES, YNECK, YPROFILES, Y, config
from .method_sweep import YCOMPACT, bank_for
from .protocol import OLD, PUB, RUN, SOURCE, check, read, write


def bundle(name):
    if name not in (*YPROFILES, *MPROFILES):
        raise ValueError(name)
    return LAB / "models" / name


def anchored(files, tag):
    from adaptive.resident_build import edit

    files["anchored_table.py"] = (
        Path(__file__).with_name("anchored_table.py").read_bytes()
    )
    if tag == "s16":
        target = "s16_integer.py"
        old = "        self.logistic = sigmoid_table()"
        new = "        from anchored_table import compact\n        self.logistic = compact(sigmoid_table())"
    else:
        target = "m04_integer.py"
        old = "            lut = {k: torch.from_numpy(data[k]).cuda() for k in data.files}"
        new = "            from anchored_table import compact\n            lut = {k: compact(torch.from_numpy(data[k]).cuda()) for k in data.files}"
    files[target] = edit(files[target].decode(), old, new).encode()


def s16_export(raw, d, report):
    from adaptive.strict_div import coordinates
    from infer import IntegersOnly, digest, network

    from . import b1
    from .person import example
    from .person_bundle import scripts
    from .trim import trim

    one = d / "one"
    report["reduction"] = trim(raw, one)
    files = scripts(OLD / "s16-stream")
    tag, model = network(one)
    if tag != "s16" or model.unused:
        raise ValueError("Invalid single-class graph")
    with IntegersOnly():
        values = b1.forward(model, example(), coordinates)
    fixture = {"mode": "base", "output_sha256": digest(values), "scans": []}
    return files, read(PUB / "06-s16/fixtures.json"), fixture, one


def pose_export(bank, key, raw, d, report):
    from bitstorage import SD4_TAG

    from .pose_bundle import fixture
    from .runtime import joint_files
    from .trim import sd4_fields

    fix = {}
    for k, fields in bank.components(key).items():
        if "codec" in fields and int(fields["codec"].item()) == SD4_TAG:
            fix[k] = sd4_fields(fields, math.prod(bank.entries[k]["shape"]))
    expected = fixture(raw)
    if fix:
        raw = d / "canonical"
        bank.export(key, raw, override=fix)
        if fixture(raw) != expected:
            raise ValueError("Changed SD4 values")
    report["sd4_tables"] = len(fix)
    files = joint_files("m04-stream", ["w8"])
    files.pop("models/w8.qms")
    spec = json.loads(files.pop("fixtures.json"))
    return files, spec, expected, raw


@torch.inference_mode()
def pack(name):
    tag = "s16" if name in YPROFILES else "m04"
    key = config(name)
    export_model(name, tag, key, bank_for(tag, [key]), bundle(name))


@torch.inference_mode()
def export_model(name, tag, key, bank, dest):
    """Build a checked bundle from a frozen bank without changing the release."""
    from adaptive.resident_measure import standalone

    from .pose_bundle import pack_model
    from .runtime import stage, verify_tree

    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        d = Path(temp)
        raw = d / "raw"
        row = bank.export(key, raw)
        bank.verify_file(key, raw)
        index = read(raw / "index.json")
        if index["release_or_addon_sha256"] != SOURCE[tag][1] or index["allow_tail"]:
            raise ValueError("Wrong upstream weights or floating escapes")
        for p in [
            LAB / tag / "dev" / (key + ".json"),
            RUN / tag / "dev" / (key + ".json"),
        ]:
            if p.is_file() and read(p)["payload_sha256"] != row["payload_sha256"]:
                raise ValueError(("Mismatch with development weights", key))
        report = {
            "profile": name,
            "model": tag,
            "key": key,
            "raw": row,
            "anchored": name in ("ylut", "mlut"),
        }
        if tag == "s16":
            files, spec, fixture, prepared = s16_export(raw, d, report)
        else:
            files, spec, fixture, prepared = pose_export(bank, key, raw, d, report)
        blob, _ = pack_model(prepared)
        if report["anchored"]:
            anchored(files, tag)
        digest = hashlib.sha256(blob).hexdigest()
        spec.update(
            default=name,
            profiles={name: {"weight": name, **fixture}},
            files={name: digest},
            modes={},
        )
        files["models/" + name + ".qms"] = blob
        files["fixtures.json"] = json.dumps(spec, indent=2).encode()
        files["README.md"] = (
            f"# {tag.upper()} 第 06 組實驗模型\n\n權重配置為 {key}。請使用單張 RGB 輸入。執行 `python -B stream_infer.py --verify-all --machine` 可核對整數模型。\n"
        ).encode()
        manifest = stage(dest / "runtime", files)
    verify_tree(dest / "runtime")
    with standalone(dest / "runtime"):
        cli = importlib.import_module("stream_infer")
        proof = cli.verify(dest / "runtime", [name])
    if proof["manifest"] != manifest:
        raise ValueError("Manifest changed")
    report.update(qms=digest, bytes=len(blob), manifest=manifest, check=proof)
    write(dest / "model.json", report)
    print(name, key, len(blob), flush=True)


@torch.inference_mode()
def baseball_metrics(bank, key, folder):
    from score_integer import s16 as evaluate

    from .s16_study import reduced

    net, _, stats = reduced(bank, key, folder)
    row = {"key": key, "single_class_sha256": stats["sha256"]}
    for task, split, count in [("bbat", "formal-val", 683), ("mlb", "test", 408)]:
        out = evaluate(
            net,
            SimpleNamespace(
                split=split, batch=8, limit=None, out=folder, integer_only=True
            ),
        )
        if out["images"] != count:
            raise ValueError("Missing images")
        row[task] = out
    return row


@torch.inference_mode()
def formal():
    from archive import setup_env

    setup_env("s16")
    keys = {"compact": YCOMPACT, "yfour": config("yfour"), **YNECK}
    bank = bank_for("s16", keys.values())
    rows = {}
    for name, key in keys.items():
        target = Y / "formal" / (name + ".json")
        if name == "compact":
            target = RUN / "s16/formal" / (key + ".json")
        if not target.exists():
            with TemporaryDirectory(dir=Y) as td:
                d = Path(td)
                write(target, baseball_metrics(bank, key, d))
        rows[name] = read(target)
        if rows[name]["key"] != key:
            raise ValueError("Changed model")
        print(name, key, rows[name]["bbat"]["ball_ap"]["AP50_95"], flush=True)
    write(Y / "bbat.json", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("pack", "detect", "crops", "score", "bbat"))
    p.add_argument("name", nargs="?")
    p.add_argument("pose", nargs="?")
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    write(RUN / "source.json", check())
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    if a.action == "bbat":
        formal()
    elif a.action == "pack":
        pack(a.name)
    elif a.name not in (*YPROFILES, "compact"):
        raise ValueError("Unknown detection")
    elif a.action == "detect":
        from .system_detect import run

        run(a.name, a.probe, bundle=bundle(a.name))
    elif a.action == "crops":
        from .system_eval import prepare

        prepare(a.name)
    else:
        from .system_pose import run

        folder = None if a.pose == "w6467" else bundle(a.pose)
        run(a.name, a.pose, a.probe, bundle=folder)


if __name__ == "__main__":
    main()
