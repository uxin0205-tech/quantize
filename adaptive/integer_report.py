"""Verify every integer archive, then link traced dtypes, compiler records and SASS."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bitstorage import load_fields
from region_layout import REGIONS, ROOT, read, write

from .ans_decoder import recover
from .data import digest, study
from .machine import FP_OPS, INTEGER_OPS, require_integer, summarize
from .package import verify_bundle
from .resident_build import OUT


def reject(value):
    raise TypeError(("Real-valued literal in a deployment file", value))


def integer_json(f):
    return json.loads(f.read_text(), parse_float=reject, parse_constant=reject)


def check_weight(tag, directory):
    idx = integer_json(directory / "index.json")
    label = integer_json(directory / "fixture.json")
    if (
        idx.get("allow_tail", True)
        or idx["packing"] != "group_v1"
        or idx["model"] != tag
        or tuple(idx["region_policy"]) != tuple(REGIONS[tag])
        or label["payload_sha256"] != idx["payload_sha256"]
        or any(
            x
            not in {
                "torch.int8",
                "torch.uint8",
                "torch.int16",
                "torch.int32",
                "torch.int64",
                "torch.bool",
            }
            for x in label["torch_types"]
        )
    ):
        raise ValueError(("Different integer schema", directory))
    files = {"fixture.json", "index.json"}
    if (directory / "weights.ans").is_file():
        file = "weights.ans"
        data = recover((directory / file).read_bytes(), idx)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "weights.bin").write_bytes(data)
            fields = load_fields(folder, idx)
    else:
        file = "weights.bin"
        fields = load_fields(directory, idx)
    files.add(file)
    kinds = Counter()
    word_fields = {}
    e = {r["key"]: r["name"] for r in idx["entries"]}
    for k, v in fields.items():
        if v.dtype == np.int16:
            word_fields[e[k.split("_", 1)[0]]] = v.size
        elif v.dtype != np.int8:
            raise TypeError((directory, k, v.dtype))
        if k.endswith(("_levels", "_tail")):
            raise ValueError(("Unexpected mixed grid or residual", k))
        kinds[str(v.dtype)] += v.size
    if tag == "m04":
        for n in ("tables.npz", "sites.json"):
            if digest(directory / n) != idx["table_checksums"][n]:
                raise ValueError("M04 lookup table checksum")
            files.add(n)
        integer_json(directory / "sites.json")
        with np.load(directory / "tables.npz", allow_pickle=False) as lut:
            for k, v in lut.items():
                if v.dtype != np.int16:
                    raise TypeError((k, v.dtype))
                kinds["lookup_int16"] += v.size
    if not kinds["int8"] or {f.name for f in directory.iterdir()} != files:
        raise ValueError(("Unaccounted files", directory))
    return {
        "payload_sha256": idx["payload_sha256"],
        "storage": file,
        "sha256": digest(directory / file),
        "policy": idx["region_policy"],
        "elements": dict(kinds),
        "int16_parameters": word_fields,
        "shape_counts": len(fields),
        "model_bytes": sum(
            (directory / f).stat().st_size for f in files - {"fixture.json"}
        ),
    }


def compressed(tag, folder):
    from .stream_fit import sources
    from .stream_package import verified

    if tag == "m04" and folder.name == "m04-covariance":
        from . import covariance_package, covariance_study

        covariance_study.verify()
        covariance_package.verified(folder)
        originals = {
            label: covariance_study.source(key) / "packed" / key
            for label, key in {
                **covariance_study.CONTROLS,
                **covariance_study.labels(),
            }.items()
        }
    elif tag == "m04" and folder.name == "m04-library":
        from . import library_package

        library_package.verified(folder)
        originals = library_package.inventory()[0]
    elif tag == "m04" and folder.name == "m04-oriented":
        from . import oriented_package

        oriented_package.verified(folder)
        originals = {
            name: OUT / oriented_package.ORIGINAL / "weights" / name
            for name in oriented_package.variants()
        }
    else:
        verified(tag, folder)
        originals = sources(tag)
    data = integer_json(folder / "fixtures.json")
    assets = {}
    for label, src in originals.items():
        row = check_weight(tag, src)
        f = folder / "models" / (label + ".qms")
        if digest(f) != data["files"][label]:
            raise ValueError("Stream checksum")
        assets[label] = {
            **row,
            "storage": f.name,
            "model_bytes": f.stat().st_size,
            "sha256": digest(f),
            "restored_model_bytes": row["model_bytes"],
        }
    return assets


def inventory(tag):
    content = {}
    for folder in sorted(OUT.glob(tag + "*")):
        if not folder.is_dir():
            continue
        name = folder.name
        if name in (tag + "-stream", "m04-covariance", "m04-oriented", "m04-library"):
            weights = compressed(tag, folder)
            content[name] = {"sha256": verify_bundle(name, OUT), "weights": weights}
            print(name, len(weights), flush=True)
            continue
        for f in folder.glob("*.json"):
            integer_json(f)
        if any(
            p.name != "weights"
            and p.name != "SHA256SUMS"
            and p.suffix not in (".md", ".py", ".json")
            for p in folder.iterdir()
        ):
            raise ValueError(("Unexpected deployment data", folder))
        weights = {
            d.name: check_weight(tag, d) for d in sorted((folder / "weights").iterdir())
        }
        if not weights:
            raise ValueError("Missing weights")
        content[name] = {"sha256": verify_bundle(name, OUT), "weights": weights}
        print(name, len(weights), flush=True)
    return content


def audit_summary(doc, strict=False):
    rows = doc["binaries"]
    # machine.parse validates the full barrier spelling. The ledger stores
    # base opcodes, so MEMBAR.SC.VC appears here as MEMBAR.
    known = INTEGER_OPS | FP_OPS | {"MEMBAR", "ERRBAR", "CGAERRBAR", "STSM"}
    if summarize(rows) != doc["summary"] or any(
        set(d["opcodes"]) - known or not d["opcodes"].get("EXIT", 0)
        for d in rows.values()
    ):
        raise ValueError("Changed machine instruction summary")
    if strict:
        require_integer(rows)
    return doc["summary"]


def compiler(ir):
    if not ir or any(v["floating_operand_types"] for v in ir.values()):
        raise ValueError("Unexpected noninteger operand")
    return {
        k: sum(v[k] for v in ir.values())
        for k in (
            "ttir_i8_dots",
            "ttir_i8_dots_with_default_precision_attribute",
            "ptx_integer_mma",
            "ptx_integer_division",
            "floating_operand_types",
        )
    }


def independent(main, proof):
    """Check that the release CLI independently exercised the same one-crop kernels."""
    file = main / "strict/independent.json"
    doc = read(file)
    current = doc["machine"]
    full = proof["machine"]
    summary = audit_summary(current, strict=True)
    seen = set()
    if doc["cases"].keys() != proof["cases"].keys():
        raise ValueError("Incomplete independent check")
    for name, row in doc["cases"].items():
        before = proof["cases"][name]
        if (
            not row["ops"]
            or set(row["types"]) - set(before["torch_types"])
            or not row["kernels"]
            or set(row["kernels"]) - set(before["kernels"])
        ):
            raise ValueError(("Different one-crop path", name))
        seen.update(row["kernels"])
    if current["binaries"] != {k: full["binaries"][k] for k in seen}:
        raise ValueError("Independent disassembly differs")
    return {"summary": summary, "sha256": digest(file)}


def collect(tag):
    assets = inventory(tag)
    main = study(tag)
    source = main / "machine.json"
    original = read(source)
    summary = audit_summary(original)
    sections = {}
    kernels = set()
    for file, entry in original["ledgers"].items():
        path = ROOT / file
        if (
            not path.resolve().is_relative_to(main.resolve())
            or digest(path) != entry["sha256"]
        ):
            raise ValueError("Wrong binary ledger")
        ledger = read(path)
        compiled = ledger["triton_cubin"]
        if set(compiled) != set(entry["ids"]) or entry["summary"] != summarize(
            {k: original["binaries"][k] for k in compiled}
        ):
            raise ValueError("Inconsistent kernel list")
        kernels.update(compiled)
        sections[str(path.relative_to(main))] = {
            "sha256": entry["sha256"],
            "profiles": len(ledger["cases"]),
            "compiler": compiler(compiled),
            "sass": entry["summary"],
        }
    if kernels != set(original["binaries"]):
        raise ValueError("Unused binary record")
    proof = read(main / "strict/verified.json")
    verified = audit_summary(proof["machine"], strict=True)
    parent = {"m04": "m04-combined", "s16": "s16-resident"}[tag]
    name = tag + "-strict"
    if (
        proof["parent"] != assets[parent]["sha256"]
        or assets[name]["weights"] != assets[parent]["weights"]
        or proof["manifest"] != digest(OUT / name / "SHA256SUMS")
        or set(proof["triton_cubin"]) != set(proof["machine"]["binaries"])
        or len(proof["cases"]) != {"m04": 25, "s16": 4}[tag]
    ):
        raise ValueError("Changed reference or quotient version")
    for r in proof["cases"].values():
        if (
            not r["product_outputs"]
            or not r["calls"]["_quotient"]
            or any(a for a, b in r.get("scans", []))
        ):
            raise ValueError("Incomplete strict trace")
    timing = read(main / "strict/benchmark.json")
    if (
        timing["package"],
        timing["reference"],
        timing["warmup"],
        timing["samples"],
    ) != (assets[name]["sha256"], proof["parent"], 6, 48):
        raise ValueError("Different benchmark pair")
    for label in proof["cases"]:
        for variant in ("default", "strict"):
            row = timing["models"][label + "_" + variant]
            for n in ("1", "8"):
                samples = row[n]["samples_ms"]
                if (
                    len(samples) != 48
                    or min(samples) <= 0
                    or np.median(samples) != row[n]["median_ms"]
                ):
                    raise ValueError("Incorrect median")
    return {
        "archives": assets,
        "standard": {
            "sections": sections,
            "summary": summary,
            "machine_sha256": digest(source),
        },
        "strict": {
            "compiler": compiler(proof["triton_cubin"]),
            "summary": verified,
            "independent": independent(main, proof),
            "product_outputs": sum(
                r["product_outputs"] for r in proof["cases"].values()
            ),
            "codes_and_headers": sum(
                r["codes_and_headers"] for r in proof["cases"].values()
            ),
            "proof_sha256": digest(main / "strict/verified.json"),
            "benchmark": timing,
        },
    }


def export(tag, out):
    report = collect(tag)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "precision": "precision.json",
        "machine": "machine.json",
        "strict": "strict/verified.json",
        "strict-independent": "strict/independent.json",
    }
    if tag == "m04":
        files["activation-precision"] = "activation/precision.json"
    for label, file in files.items():
        data = (study(tag) / file).read_bytes()
        with (out / f"{tag}-{label}.json").open("xb") as f:
            f.write(data)
    write(out / f"{tag}-integer.json", report)
    print(tag, report["strict"]["summary"]["kernels"], "strict kernel variants")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("s16", "m04"))
    p.add_argument("--inventory", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "docs")
    a = p.parse_args()
    if a.inventory:
        print("Verified", len(inventory(a.tag)), "bundles")
    else:
        export(a.tag, a.out)
