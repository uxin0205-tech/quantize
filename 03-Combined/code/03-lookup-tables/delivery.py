"""Install the fixed ROM images and their independent decoder beside the two deployments."""

import hashlib
from pathlib import Path

from final06.protocol import ROOT, RUN, read, sha, write
from final06.runtime import verify_tree

from .rom_read import verify

DEST = ROOT / "deploy/06-delta"
LUT = RUN / "thesis/review/02-lut"


def install(src, dest):
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(src.read_bytes())
    if sha(src) != sha(dest):
        raise ValueError(f"Conflicting destination {dest}")


def rom(tag):
    folder = DEST / ("06-" + tag)
    verify_tree(folder)
    audit = read(LUT / f"{tag}.json")
    deployment = read(LUT / f"{tag}-deployment.json")
    evidence = read(LUT / "rom" / f"{tag}.json")
    raw, delta = (LUT / "rom" / f"{tag}-{mode}.bin" for mode in ("raw", "delta"))
    if not (
        sha(folder / "SHA256SUMS") == deployment["manifest"]
        and audit["qms"] == deployment["qms"] == evidence["model"]
        and sha(raw) == evidence["data"]["raw"]["sha256"]
        and sha(delta) == deployment["rom"] == evidence["data"]["delta"]["sha256"]
    ):
        raise ValueError("Incorrect ROM or package")
    cursor = address = 0
    entries = []
    data = raw.read_bytes()
    for t, n in zip(
        audit["modes"]["delta"]["tables"],
        evidence["data"]["delta"]["table_bytes"],
        strict=True,
    ):
        size = t["raw"]
        width = t["block"]
        shift = max(width.bit_length() - 1, 0)
        if (width and 1 << shift != width) or n != t["bytes"] + 8 * t["eligible"]:
            raise ValueError(t["name"])
        entries.append(
            {
                "name": t["name"],
                "offset": address,
                "bytes": n,
                "count": t["n"],
                "header": t["eligible"],
                "shift": shift,
                "raw_bytes": size,
                "raw_sha256": hashlib.sha256(data[cursor : cursor + size]).hexdigest(),
            }
        )
        cursor += size
        address += n
    desc = {
        "sha256": sha(delta),
        "raw_sha256": sha(raw),
        "raw_bytes": len(data),
        "tables": entries,
    }
    print(tag, verify(delta.read_bytes(), desc))
    install(delta, DEST / "rom" / delta.name)
    return desc


def main():
    folder = DEST / "rom"
    folder.mkdir(exist_ok=True)
    layout = {tag: rom(tag) for tag in ("s16", "m04")}
    entries = [t for m in layout.values() for t in m["tables"]]
    sizes = (sum(t["raw_bytes"] for t in entries), sum(t["bytes"] for t in entries))
    if (
        sizes != (212418, 145443)
        or len(entries) != 25
        or sum(bool(t["shift"]) for t in entries) != 9
    ):
        raise ValueError("Accounting mismatch")
    write(folder / "layout.json", layout)
    install(Path(__file__).with_name("rom_read.py"), folder / "rom_read.py")
    install(Path(__file__).with_name("deployment.md"), DEST / "README.md")


if __name__ == "__main__":
    main()
