"""Verify and distribute standalone M04 integer control studies."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from region_layout import read

from .data import digest
from .m04_data import TAG
from .machine import require_integer, summarize
from .package import checksums, verify_bundle
from .resident_build import OUT
from .stream_package import write_runtime


def verified_evidence(folder, fp, evidence):
    spec = read(folder / "fixtures.json")
    if (
        evidence["manifest"] != fp
        or evidence["tag"] != TAG
        or evidence["graph"]
        or evidence["profiles"].keys() != spec["profiles"].keys()
    ):
        raise ValueError("Missing device evidence")
    machine = evidence["machine"]
    require_integer(machine["binaries"])
    if machine["summary"] != summarize(machine["binaries"]):
        raise ValueError("Device summary changed")
    supported = {
        "torch." + t for t in ("bool", "int8", "uint8", "int16", "int32", "int64")
    }
    seen = set()
    for label, row in evidence["profiles"].items():
        if (
            not row["kernels"]
            or not row["ops"]
            or not row["types"]
            or set(row["types"]) - supported
            or row["outputs"] != spec["profiles"][label]["output_sha256"]
        ):
            raise ValueError("Different integer graph")
        seen.update(row["kernels"])
    if seen != machine["binaries"].keys():
        raise ValueError("Incomplete disassembly")
    return fp


def publish_bundle(name, runtime, verified):
    target = OUT / name
    final = OUT / (name + "-adaptive.zip")
    if not target.exists() and not final.exists():
        fp = verified(runtime)
        with TemporaryDirectory(dir=OUT) as tmp:
            stage = Path(tmp)
            dest = stage / name
            files = {
                str(f.relative_to(runtime)): f.read_bytes()
                for f in runtime.rglob("*")
                if f.is_file() and f.name != "SHA256SUMS"
            }
            write_runtime(dest, files)
            if digest(dest / "SHA256SUMS") != fp:
                raise ValueError("Different distribution")
            with ZipFile(
                stage / final.name, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as z:
                for f in sorted(dest.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(stage))
            verify_bundle(name, stage)
            dest.rename(target)
            (stage / final.name).rename(final)
    verified(target)
    print(name, verify_bundle(name, OUT))
    checksums(OUT)
