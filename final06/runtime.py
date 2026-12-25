"""Assemble 06 run directories without altering prior experiments or releases."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from adaptive.package import verify_bundle
from adaptive.resident_build import edit
from adaptive.stream_package import write_runtime

from .protocol import OLD, PUB, RUN, check, read, sha, write

GROUPS = {
    "m04": (
        "m04-stream",
        [
            "w6467",
            "w5447",
            "w8",
            "w4447",
            "w3338",
            "large3338",
            "w2338",
            "half2228",
            "pair2228",
            "switch2228",
        ],
    ),
    "direction": ("m04-oriented", ["qa_x", "qa_t", "qa_o"]),
}


def stage(folder, files):
    for k, v in files.items():
        if k.endswith(".py"):
            compile(v, k, "exec")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as d:
        tmp = Path(d) / "model"
        write_runtime(tmp, files)
        if not folder.exists():
            tmp.rename(folder)
        verify_tree(folder)
        if any((folder / k).read_bytes() != v for k, v in files.items()):
            raise ValueError(("Different release in", folder))
        if set(members(folder)) != set(files) | {"SHA256SUMS"}:
            raise ValueError("Unexpected release member")
    return sha(folder / "SHA256SUMS")


def members(root):
    return sorted(str(f.relative_to(root)) for f in root.rglob("*") if f.is_file())


def verify_tree(root):
    names = members(root)
    listing = "".join(f"{sha(root / k)}  {k}\n" for k in names if k != "SHA256SUMS")
    if listing != (root / "SHA256SUMS").read_text():
        raise ValueError(("Manifest differs", root))


def archive(source, name, target=PUB):
    verify_tree(source)
    target.mkdir(exist_ok=True, parents=True)
    path = target / (name + ".zip")
    files = members(source)
    if not path.exists():
        with TemporaryDirectory(dir=target) as t:
            new = Path(t) / path.name
            with ZipFile(new, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
                for rel in files:
                    z.write(source / rel, name + "/" + rel)
            path.hardlink_to(new)
    with ZipFile(path) as z:
        if z.namelist() != [name + "/" + k for k in files] or any(
            z.read(name + "/" + k) != (source / k).read_bytes() for k in files
        ):
            raise ValueError(("ZIP mismatch", name))
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}


def tile_source(code):
    code = edit(
        code,
        "        pairs = rshift(q.long()[:, :, None] * v[:, None], P).int()",
        "        from joint4 import select",
    )
    a = code.index('        mass = softplus("mass", project("selector", pairs)')
    b = code.index('        a = project("direct", chosen)', a)
    code = (
        code[:a]
        + "        chosen, selected, peak, total = select(q, v, project, softplus, rshift, P)\n"
        + code[b:]
    )
    return edit(
        code,
        "mass.gather(-1, selected[..., None]).long() * U, mass.sum(-1, keepdim=True)",
        "peak * U, total",
    )


def joint_files(parent, profiles):
    source = OLD / parent
    verify_bundle(parent, OLD)
    meta = read(source / "fixtures.json")
    selected = {k: meta["profiles"][k] for k in profiles}
    if any(v["mode"] != "base" for v in selected.values()):
        raise ValueError(
            "The 06 baseline requires A8 and full fixed-point feature boundaries"
        )
    meta.update(
        profiles=selected,
        modes={},
        default=profiles[0],
        files={v["weight"]: meta["files"][v["weight"]] for v in selected.values()},
    )
    files = {
        p.name: p.read_bytes()
        for p in source.glob("*.py")
        if p.name != "export_profile.py"
    }
    files["joint4.py"] = Path(__file__).with_name("joint4.py").read_bytes()
    files["m04_integer.py"] = tile_source(files["m04_integer.py"].decode()).encode()
    files["stream_infer.py"] = edit(
        files["stream_infer.py"].decode(), "choices=range(1, 17)", "choices=(1,)"
    ).encode()
    for key, expected in meta["files"].items():
        file = "models/" + key + ".qms"
        if sha(source / file) != expected:
            raise ValueError("Changed weights")
        files[file] = (source / file).read_bytes()
    files["fixtures.json"] = json.dumps(meta, ensure_ascii=False, indent=2).encode()
    files["README.md"] = (
        """# 第 06 組的 M04 整數推論

輸入為 UINT8 的 RGB 人框，每人 3 × 256 × 192。命令列逐人執行。關節以 4、4、4、4、1 個一組分開選格。每個關節保留全部 48 格與完整信心值計算。座標 xy 以 INT16 保存，每單位為 1/128 像素。score 每單位為 1/32768。selected 是選中的格號。

```bash
sha256sum --quiet --check SHA256SUMS
python -B stream_infer.py --verify-all --machine
python -B stream_infer.py --input people.npy --out result.npz --audit
```

可用的 --profile 參數依序為 """
        + "、".join(profiles)
        + "。預設為 "
        + profiles[0]
        + "。\n"
    ).encode()
    return files


def prepare(label):
    write(RUN / "source.json", check())
    files = joint_files(*GROUPS[label])
    folder = RUN / label / "joint4"
    print(label, stage(folder, files), flush=True)


def publish(label):
    from adaptive.comparison_bundle import verified_evidence

    folder = RUN / label / "joint4"
    meta = read(folder / "fixtures.json")
    proof = read(folder.parent / "machine.json")
    verified_evidence(folder, sha(folder / "SHA256SUMS"), proof)
    result = read(folder.parent / "joint4-check.json")
    if result["manifest"] != proof["manifest"] or set(result["cases"]) != set(
        meta["profiles"]
    ):
        raise ValueError("No matched Joint4 verification")
    name = "06-" + label
    files = {k: (folder / k).read_bytes() for k in members(folder) if k != "SHA256SUMS"}
    dest = PUB / name
    stage(dest, files)
    zip_info = archive(dest, name)
    write(folder.parent / "published.json", zip_info)
    print(zip_info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "publish"))
    p.add_argument("label", choices=tuple(GROUPS))
    a = p.parse_args()
    (prepare if a.action == "prepare" else publish)(a.label)
