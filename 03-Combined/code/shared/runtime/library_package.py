"""One strict integer runtime for all distinct M04 deployment decisions."""

import argparse
import json
import re
from functools import cache
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bitstorage import load_fields, unpack
from region_layout import REGIONS, read, region

from . import stream_decode
from . import stream_fit as codec
from .comparison_bundle import publish_bundle, verified_evidence
from .data import digest, study
from .deployment_profiles import A8, PROGRAM, inspect, plans
from .export_profile import usage
from .library_codec import basic_selector
from .m04_data import TAG, receipt
from .resident_build import OUT, edit
from .stream_package import catalog, scripts, write_runtime
from .strict_source import imports

NAME = "m04-library"
BASE = study(TAG) / "library"
RUNTIME = BASE / "runtime"


def safe(label):
    name = label.lower().replace("-", "_").replace("/", "_")
    if not re.fullmatch("[a-z0-9_]+", name):
        raise ValueError(("Invalid profile", name))
    return name


@cache
def inventory():
    weights = {}
    profiles = {}
    aliases = {}
    records = {}
    identities = {}
    modes = {}
    for plan in plans():
        label = safe(plan.id)
        payload = plan.config["payload"]
        if plan.group not in PROGRAM:
            folder = plan.formal[0] / "packed" / plan.config["weight"]
            if payload in identities:
                raise ValueError("Unexpected repeated source")
            if (
                digest(folder / "weights.bin") != payload
                or read(folder / "index.json")["payload_sha256"] != payload
            ):
                raise ValueError("Different original model")
            identities[payload] = label
            weights[label] = folder
            row = read(folder / "fixture.json")
            scans = row["scan_saturations_updates"]
            if row["payload_sha256"] != payload:
                raise ValueError("Incorrect fixture")
        else:
            row = read(OUT / plan.package / "profiles.json")["settings"][plan.name]
            scans = row["scans"]
        if (
            not plan.inputs
            or sum(t[1] for t in scans) != 847872
            or any(t[0] for t in scans)
        ):
            raise ValueError(("Bad recurrence reference", plan.id))
        key = identities[payload]
        if weights[key].name != plan.config["weight"]:
            raise ValueError("Method mismatch")
        pair = (plan.inputs, plan.features)
        mode = "base"
        if pair != (A8, None):
            mode = modes.setdefault(pair, label)
        case = (key, mode)
        expected = {
            "weight": key,
            "mode": mode,
            "output_sha256": row["output_sha256"],
            "scans": scans,
        }
        ref = records.setdefault(case, label)
        if profiles.setdefault(ref, expected) != expected or plan.id in aliases:
            raise ValueError("Inconsistent profile alias")
        aliases[plan.id] = ref
    if (len(weights), len(profiles), len(aliases)) != (84, 123, 132):
        raise ValueError("Unexpected distinct model count")
    return (
        weights,
        profiles,
        aliases,
        {name: list(pair) for pair, name in modes.items()},
    )


@cache
def saved():
    paths = {}
    for source in (study(TAG) / "stream", study(TAG) / "twin/stream"):
        for f in sorted(source.glob("*/score.json")):
            row = read(f)
            if row.get("tag") == TAG:
                paths[tuple(sorted(row["source"].items()))] = f.parent
    return paths


def encoded(label, raw):
    return saved().get(
        tuple(sorted(codec.identity(raw).items())), BASE / "stream" / label
    )


def check(label, src, folder, restore=True):
    path = encoded(label, src)
    score = read(path / "score.json")
    blob = folder / "models" / (label + ".qms") if folder else path / "model.qms"
    modes = {
        k for k, r in codec.OPTIONS.items() if not r[2] or "2" in inspect(src)["widths"]
    }
    if (
        score["tag"] != TAG
        or codec.identity(src) != score["source"]
        or digest(blob) != score["sha256"]
        or score["original"]
        != sum(f.stat().st_size for f in (src / k for k in score["source"]))
        or blob.stat().st_size != score["bytes"]
        or set(score["rows"]) != modes
        or score["rows"][score["choice"]]["total"] != score["bytes"]
        or min(v["total"] for v in score["rows"].values()) != score["bytes"]
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in score["recipe"].items()
        )
        or (restore and codec.recover(blob.read_bytes()) != codec.read_model(src))
    ):
        raise ValueError(("File changed", label))
    return score


def prepare(src):
    """Use the measured region widths even when several tags share one width."""
    widths = inspect(src)["widths"]
    plain = codec.read_model(src)
    idx = codec.header_of(plain["index.json"])
    data = load_fields(src, idx)
    positions = {k: i for i, (k, _, _) in enumerate(idx["arrays"])}
    items, scales, symbols = [], [], []
    for entry in idx["entries"]:
        group = region(TAG, entry)
        if group is None:
            continue
        zone = list(REGIONS[TAG]).index(group)
        bits = int(widths[zone])
        key = entry["key"]
        q = key + ("_grid" if bits == 8 else "_stream")
        m = key + "_mult"
        items.append((positions[q], positions[m], zone, bits))
        scales.append(data[m].reshape(-1).view(np.uint8))
        symbols.append(
            data[q].reshape(-1).view(np.uint8)
            if bits == 8
            else unpack(data[q], prod(entry["shape"]), bits)
        )
    rows, keep = codec.shape_info(idx, items)
    side = {k: data[k].tobytes() for k in keep}
    return plain, items, rows, side, np.concatenate(scales), np.concatenate(symbols)


standard = stream_decode.multiplier_info


def selector(key, bits, m, side):
    if bits == 2 and side[key + "_codec"][0] in (97, 98):
        return basic_selector(key, m, side)
    return standard(key, bits, m, side)


@patch.object(stream_decode, "multiplier_info", selector)
def fit():
    weights, _, _, _ = inventory()
    for label, src in weights.items():
        path = encoded(label, src)
        if not (path / "score.json").exists():
            with patch.multiple(
                codec,
                sources=lambda tag: weights,
                study=lambda tag: BASE,
                prepare=prepare,
            ):
                codec.analyse(TAG, label, True)
        score = check(label, src, None)
        print("Checked", label, score["bytes"], flush=True)


def guide(spec, aliases, rows):
    lines = [
        "# M04　全部部署設定的嚴格整數推論",
        "",
        "132 筆研究紀錄使用 84 份不同的權重，共有 123 種不同的推論設定。預設為平衡版。每次只需載入一份 .qms 檔。",
        "",
        *usage(spec),
        "若只需要一份，可匯出獨立 ZIP。在解壓的目錄中驗證，不需原本的權重庫。",
        "",
        "```bash",
        "python -B export_profile.py --profile twin_qh --out m04-twin_qh.zip",
        "```",
        "",
        "四區依序為一般骨幹、SS2D、Transformer、讀出。表內的 bytes 包含所有整數權重、常數和查表，不含程式。數筆研究紀錄可對應同一設定，前提是整數權重、四區輸入與特徵規則以及內建驗證輸出都相同。",
        "",
        "| 原實驗 | 可傳入 --profile 的名稱 | 權重檔代號 | bytes |",
        "|---|---|---|---:|",
    ]
    for identifier, name in aliases.items():
        key = spec["profiles"][name]["weight"]
        lines.append(f"| {identifier} | {name} | {key} | {rows[key]['bytes']:,} |")
    return "\n".join(lines) + "\n"


def range_scripts(files):
    """Also support the resident package's shifted and refitted A4 steps."""
    name = "activation_ranges.py"
    code = imports((OUT / "m04-resident" / name).read_text(), "bounded")
    # The input and its code always have matching signs. Both scale estimates
    # are clamped to 1..32767. Saturating at 15 bits is therefore exact. The
    # shifted denominator in the optional refit needs the wider type.
    code = edit(
        code, "(high + unit // 2) // unit", "bounded(high + unit // 2, unit, 15)"
    )
    code = edit(code, "(high + div - 1) // div", "bounded(high + div - 1, div, 15)")
    code = edit(
        code,
        "(dot + (norm // 2)) // norm",
        "bounded(dot + (norm >> 1), norm.to(tl.int64), 15)",
    )
    compile(code, name, "exec")
    files[name] = code.encode()
    name = "stream_infer.py"
    code = edit(
        files[name].decode(),
        "        install(model, operands, None)",
        '        if "4g" in operands:\n            from activation_ranges import apply\n            apply(model, operands)\n        else:\n            install(model, operands, None)',
    )
    compile(code, name, "exec")
    files[name] = code.encode()


def metadata(rows):
    _, profiles, aliases, modes = inventory()
    spec = {
        **catalog(TAG, ["w8"]),
        "default": aliases["resident/balanced"],
        "files": {k: d["sha256"] for k, d in rows.items()},
        "profiles": profiles,
        "modes": modes,
    }
    files = {k: code.encode() for k, code in scripts(TAG).items()}
    old = b'if tag == 98:\n        return m, unpack_selector(side[key + "_choice"], len(m))'
    new = b"if tag in (97, 98):\n        from library_codec import basic_selector\n        return basic_selector(key, m, side)"
    name = "stream_decode.py"
    if files[name].count(old) != 1:
        raise ValueError("Unexpected two-bit selector reader")
    files[name] = files[name].replace(old, new)
    files["library_codec.py"] = (
        Path(__file__).with_name("library_codec.py").read_bytes()
    )
    compile(files[name], name, "exec")
    range_scripts(files)
    files["fixtures.json"] = json.dumps(spec, ensure_ascii=False, indent=2).encode()
    files["README.md"] = guide(spec, aliases, rows).encode()
    return files


def validate(folder):
    weights, _, aliases, _ = inventory()
    rows = {label: check(label, src, folder, False) for label, src in weights.items()}
    if read(BASE / "sizes.json") != {"models": rows, "aliases": aliases}:
        raise ValueError("Different library")
    files = metadata(rows)
    layout = {str(v.relative_to(folder)) for v in folder.rglob("*") if v.is_file()}
    expected = set(files) | {"models/" + k + ".qms" for k in rows}
    if layout != expected | {"SHA256SUMS"} or any(
        (folder / k).read_bytes() != v for k, v in files.items()
    ):
        raise ValueError("Invalid code or profile specification")
    listing = "".join(f"{digest(folder / k)}  {k}\n" for k in sorted(expected))
    if listing != (folder / "SHA256SUMS").read_text():
        raise ValueError("Incorrect manifest")
    return digest(folder / "SHA256SUMS")


def verified(folder):
    return verified_evidence(folder, validate(folder), read(BASE / "verified.json"))


def stage():
    if not RUNTIME.exists():
        weights, _, aliases, _ = inventory()
        with TemporaryDirectory(dir=BASE) as t:
            temp = Path(t) / "library"
            rows = {
                name: check(name, path, None, False) for name, path in weights.items()
            }
            files = metadata(rows)
            write_runtime(temp, files)
            for name, path in weights.items():
                file = encoded(name, path) / "model.qms"
                (temp / "models" / (name + ".qms")).write_bytes(file.read_bytes())
            names = sorted(
                str(f.relative_to(temp))
                for f in temp.rglob("*")
                if f.is_file() and f.name != "SHA256SUMS"
            )
            (temp / "SHA256SUMS").write_text(
                "".join(f"{digest(temp / k)}  {k}\n" for k in names)
            )
            receipt(BASE / "sizes.json", {"models": rows, "aliases": aliases})
            validate(temp)
            temp.rename(RUNTIME)
    else:
        validate(RUNTIME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish", "verify"))
    action = parser.parse_args().action
    if action == "prepare":
        fit()
        stage()
    elif action == "publish":
        publish_bundle(NAME, RUNTIME, verified)
    else:
        print(verified(OUT / NAME))
