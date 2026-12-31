"""Consolidate byte-identical single-class models with one shared INT16 runtime."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from assess import check_bundle, freeze, qms
from config import DEST, ROM, model_path, read, sha
from evidence import publish
from final06.runtime import stage, verify_tree
from rates import BEST

ROOT = DEST / "models"
RUNTIME = ROOT / "runtime"
INDEX = ROOT / "index.csv"


def rank(plan, name):
    r = plan[name]
    return (
        -r["backbone"],
        ("PTQ", "inherited", "reduced").index(r["condition"]),
        r["seed"] or 0,
    )


def pack():
    plan = freeze()
    ROOT.mkdir(parents=True, exist_ok=True)
    rom = ROOT / "rom"
    rom.mkdir(exist_ok=True)
    for filename in ("layout.json", "s16-int16.bin"):
        f = rom / filename
        if not f.exists():
            with TemporaryDirectory(dir=ROOT) as tmp:
                copy = Path(tmp) / filename
                copy.write_bytes((ROM / filename).read_bytes())
                copy.rename(f)
        assert sha(f) == sha(ROM / filename)
    records = []
    files = {}
    meta = None
    entries = {}
    sums = {}
    for name in sorted(plan, key=lambda n: rank(plan, n)):
        rec = plan[name]
        p = check_bundle(name, rec)
        folder = model_path(name) / "runtime"
        code = {f.name: f.read_bytes() for f in folder.glob("*.py")}
        if not files:
            files.update(code)
        assert {k: v for k, v in files.items() if k.endswith(".py")} == code
        item = read(folder / "fixtures.json")
        assert item.pop("default") == name
        entry = item.pop("profiles")[name]
        assert entry["weight"] == name and item.pop("files") == {name: p["qms"]}
        if meta is None:
            meta = item
        assert meta == item
        entries[name] = entry
        sums[name] = p["qms"]
        model = "models/" + name + ".qms"
        files[model] = qms(name).read_bytes()
        cfg = rec["condition"]
        seed = rec["seed"]
        step = {"PTQ": "", "inherited": 1, "reduced": read(BEST)["divisor"]}[cfg]
        records.append(
            dict(
                profile=name,
                backbone=f"C{rec['backbone']}",
                neck="H5",
                person="C7",
                ball_bat="H6",
                phase=cfg,
                lr_divisor=step,
                seed=seed or "",
                bytes=p["bytes"],
                MiB=p["bytes"] / 2**20,
                weights="runtime/" + model,
                sha256=p["qms"],
            )
        )
    assert len(records) == len(set(sums.values())) == 7
    assert all(r["backbone"] == "C6" for r in records)
    meta.update(default="c6ptq", profiles=entries, files=sums)
    files["fixtures.json"] = json.dumps(meta, indent=2).encode()
    manifest = stage(RUNTIME, files)
    verify_tree(RUNTIME)
    for r in records:
        assert sha(ROOT / r["weights"]) == r["sha256"]
    publish(INDEX, records)
    print("Shared runtime", len(records), "verified", manifest)


if __name__ == "__main__":
    assert __debug__
    pack()
