"""Build a single standalone package of fixed-width integer models and their strict runtime."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from region_layout import ROOT as PROJECT
from region_layout import read

from .data import digest, study
from .export_profile import usage
from .machine import require_integer, summarize
from .package import checksums, verify_bundle
from .resident_build import OUT
from .stream_decode import header_of, recover
from .stream_fit import identity, read_model, sources

SRC = Path(__file__).parent
ATTACH = (
    "stream_infer.py",
    "stream_decode.py",
    "ans_decoder.py",
    "graph_replay.py",
    "export_profile.py",
)


def base(tag):
    return study(tag) / "stream"


def summary(tag, label):
    directory = base(tag) / label
    score = read(directory / "score.json")
    if (
        score["tag"] != tag
        or score["name"] != label
        or any(digest(SRC / (name + ".py")) != h for name, h in score["recipe"].items())
        or score["sha256"] != digest(directory / "model.qms")
        or score["source"] != identity(sources(tag)[label])
        or (directory / "model.qms").stat().st_size != score["bytes"]
        or score["rows"][score["choice"]]["total"] != score["bytes"]
        or score["bytes"] != min(d["total"] for d in score["rows"].values())
    ):
        raise ValueError(("Model record disagrees with integer source", label))
    return score


def catalog(tag, subset=None):
    source = sources(tag)
    chosen = list(source) if subset is None else list(subset)
    profiles = {}
    files = {}
    modes = {}
    for label in chosen:
        row = read(source[label] / "fixture.json")
        data = read_model(source[label])
        idx = header_of(data["index.json"])
        if idx["model"] != tag or row["payload_sha256"] != idx["payload_sha256"]:
            raise ValueError(("Wrong weight binding", label))
        files[label] = summary(tag, label)["sha256"]
        profiles[label] = {
            "weight": label,
            "mode": "base",
            "output_sha256": row["output_sha256"],
            "scans": row.get("scan_saturations_updates", []),
        }
    if tag == "m04":
        for name, row in read(OUT / "m04-strict/profiles.json")["settings"].items():
            label, mode = name.split("_", 1)
            if label not in chosen:
                continue
            if mode == "base":
                if (
                    profiles[label]["output_sha256"] != row["output_sha256"]
                    or profiles[label]["scans"] != row["scans"]
                ):
                    raise ValueError("Original controls differ")
                continue
            pair = [row["inputs"], row["features"]]
            if modes.setdefault(mode, pair) != pair:
                raise ValueError("Different feature policy")
            profiles[name] = {
                "weight": label,
                "mode": mode,
                "output_sha256": row["output_sha256"],
                "scans": row["scans"],
            }
    default = "w6467" if tag == "m04" else "compact"
    proof = read(study(tag) / "strict/verified.json")
    output_notes = (
        (
            (PROJECT / "docs/s16.md")
            .read_text()
            .split("## 輸出", 1)[1]
            .split("## 在 Python", 1)[0]
        ).strip()
        if tag == "s16"
        else ""
    )
    return {
        "tag": tag,
        "default": default if default in profiles else chosen[0],
        "environment": {k: proof[k] for k in ("gpu", "torch", "triton")},
        "output_notes": output_notes,
        "input": [3, 256, 192] if tag == "m04" else [3, 384, 640],
        "modes": modes,
        "profiles": profiles,
        "files": files,
    }


def scripts(tag):
    verify_bundle(tag + "-strict", OUT)
    parent = OUT / (tag + "-strict")
    py = {}
    for file in parent.glob("*.py"):
        if file.name in ("combined_infer.py", "ans_verify.py", "ans_decoder.py"):
            continue
        src = file.read_text()
        if file.name in ("strict_check.py", "infer.py"):
            if src.count("@torch.inference_mode()\ndef main():") != 1:
                raise ValueError("Unexpected CLI source")
            src = src.split("@torch.inference_mode()\ndef main():")[0].rstrip() + "\n"
        # Stream callers provide a read-only in-memory model tree. Only coerce
        # plain strings to Path. No math or checksum logic changes in the loader.
        if file.name in ("infer.py", "integer_ops.py", "m04_integer.py"):
            key = "folder" if file.name == "infer.py" else "path"
            assignment = f"{key} = Path({key})"
            if src.count(assignment) != 1:
                raise ValueError(("Unexpected integer loader", file.name))
            src = src.replace(
                assignment, f"{assignment} if isinstance({key}, str) else {key}"
            )
        py[file.name] = src
    # The stream restores an ordinary weights.bin, including for S16.
    py["bitstorage.py"] = (PROJECT / "bitstorage.py").read_text()
    py.update({k: (SRC / k).read_text() for k in ATTACH})
    for k, src in py.items():
        compile(src, k, "exec")
    return py


def guide(tag, c):
    name = c["default"]
    m04 = tag == "m04"
    layout = (
        "一般骨幹、SS2D、Transformer、讀出" if m04 else "骨幹、特徵融合、Detect、Pose"
    )
    lines = [
        f"# {tag.upper()}　單檔整數模型與嚴格除法推論",
        "",
        f"四區依序為{layout}。預設載入 {name}。每個 models/*.qms 檔包含單一模型的權重、倍率、偏差、碼表、查表與索引。",
        "",
        *usage(c),
        "可用以下指令另存只含一個設定與必要程式的 ZIP。省略 --profile 會選預設值。指定單檔表格中存在的完整設定名稱，可同時保留指定的特徵處理方式。",
        "",
        "```bash",
        f"python -B export_profile.py --profile {name} --out {tag}-{name}.zip",
        "```",
        "",
        "| --profile | 四區權重代號 | 單檔 bytes |",
        "|---|---|---:|",
    ]
    for k in c["files"]:
        policy = read(sources(tag)[k] / "index.json")["region_policy"]
        lines.append(
            f"| {k} | {' / '.join(policy.values())} | {summary(tag, k)['bytes']:,} |"
        )
    if m04:
        lines.extend(
            [
                "",
                "預設矩陣輸入 A8，跨層資料使用 INT32。下列設定也會壓縮矩陣輸入或跨層資料，權重檔不變。應分別評估準確率。",
                "",
                "| 後綴 | 矩陣輸入 | 跨層儲存 |",
                "|---|---|---|",
            ]
        )
        for mode, (ops, feature) in c["modes"].items():
            lines.append(
                f"| _{mode} | {ops.replace('_', ' / ')} | {(feature or 'INT32').replace('_', ' / ')} |"
            )
        eligible = [k for k in c["files"] if k + "_both" in c["profiles"]]
        if eligible:
            lines.extend(
                [
                    "",
                    f"可加後綴的模型有 {'、'.join(eligible)}。例如 {eligible[0]}_both。",
                ]
            )
    else:
        lines += ["", "## 輸出", c["output_notes"]]
    return "\n".join(lines) + "\n"


def contents(tag, subset=None):
    cat = catalog(tag, subset)
    out = {name: text.encode() for name, text in scripts(tag).items()}
    out["README.md"] = guide(tag, cat).encode()
    out["fixtures.json"] = (
        json.dumps(cat, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for label in cat["files"]:
        out["models/" + label + ".qms"] = (base(tag) / label / "model.qms").read_bytes()
    return out


def write_runtime(folder, files):
    folder.mkdir()
    (folder / "models").mkdir()
    for k, buf in files.items():
        (folder / k).write_bytes(buf)
    manifest = "".join(f"{digest(folder / k)}  {k}\n" for k in sorted(files))
    (folder / "SHA256SUMS").write_text(manifest)


def validate(tag, folder, subset=None):
    expected = contents(tag, subset)
    actual = {str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()}
    if actual != set(expected) | {"SHA256SUMS"} or any(
        (folder / k).read_bytes() != v for k, v in expected.items()
    ):
        raise ValueError("Different runtime or file list")
    listing = "".join(f"{digest(folder / k)}  {k}\n" for k in sorted(expected))
    if (folder / "SHA256SUMS").read_text() != listing:
        raise ValueError("Checksum list changed")
    for label, src in sources(tag).items():
        if subset is not None and label not in subset:
            continue
        if recover(expected["models/" + label + ".qms"]) != read_model(src):
            raise ValueError("Incorrect decoded payload")
    return digest(folder / "SHA256SUMS")


def verified(tag, folder):
    fp = validate(tag, folder)
    c = read(folder / "fixtures.json")
    runs = read(base(tag) / "verified.json")
    if (
        runs["tag"] != tag
        or runs["manifest"] != fp
        or runs["graph"]
        or runs["profiles"].keys() != c["profiles"].keys()
        or runs["machine"]["summary"] != summarize(runs["machine"]["binaries"])
    ):
        raise ValueError("Incomplete GPU report")
    require_integer(runs["machine"]["binaries"])
    seen = set()
    for label, record in runs["profiles"].items():
        if (
            record["outputs"] != c["profiles"][label]["output_sha256"]
            or not record["ops"]
            or not record["kernels"]
            or set(record["types"])
            - {
                "torch." + u
                for u in ("bool", "int8", "uint8", "int16", "int32", "int64")
            }
        ):
            raise ValueError("Unexpected GPU output")
        seen.update(record["kernels"])
    if seen != set(runs["machine"]["binaries"]):
        raise ValueError("Missing disassembly")
    return fp


def publish(tag):
    name = tag + "-stream"
    runtime = base(tag) / "runtime"
    final = OUT / name
    archive = OUT / (name + "-adaptive.zip")
    if not archive.exists() and not final.exists():
        fp = verified(tag, runtime)
        with TemporaryDirectory(dir=OUT) as tmp:
            d = Path(tmp)
            dest = d / name
            write_runtime(dest, contents(tag))
            if digest(dest / "SHA256SUMS") != fp:
                raise ValueError("Runtime differs")
            z = d / archive.name
            with ZipFile(z, "x", compression=ZIP_DEFLATED, compresslevel=6) as f:
                for p in sorted(dest.rglob("*")):
                    if p.is_file():
                        f.write(p, p.relative_to(d))
            verify_bundle(name, d)
            dest.rename(final)
            z.rename(archive)
    verified(tag, final)
    print(name, verify_bundle(name, OUT))
    checksums(OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=("m04", "s16"))
    p.add_argument("action", choices=("stage", "publish", "preview"))
    a = p.parse_args()
    if a.action == "publish":
        publish(a.tag)
    elif a.action == "stage":
        folder = base(a.tag) / "runtime"
        if not folder.exists():
            write_runtime(folder, contents(a.tag))
        print(validate(a.tag, folder))
    else:
        chosen = [
            k for k in sources(a.tag) if (base(a.tag) / k / "score.json").exists()
        ]
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "preview"
            write_runtime(target, contents(a.tag, chosen))
            print(chosen, validate(a.tag, target, chosen))
