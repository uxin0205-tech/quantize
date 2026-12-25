"""Export one validated integer profile from an unpacked stream release. Stdlib only."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def usage(spec):
    name = spec["default"]
    proof = spec["environment"]
    m04 = spec["tag"] == "m04"
    info = (
        "輸入為外部對齊的 3 × 256 × 192 單人裁切。輸出 xy 是 1/128 像素的 INT16，score 是 1/32768 的 INT16，selected 是格號。"
        if m04
        else "輸入為已完成外部縮放與補邊的 3 × 384 × 640 影像。輸出為整數框、分數與端點，縮放單位見下方。"
    )
    return [
        "啟動時在 CPU 解碼並核對雜湊，直接從記憶體載入，不把解碼的權重寫回磁碟。GPU 上保存打包後的整數索引。中間運算使用 INT32 或 INT64，敏感狀態或常數可為 INT16。推論沒有浮點權重或浮點備援層。機器指令檢查涵蓋實際用到的自訂 Triton 核心，未涵蓋 PyTorch 函式庫內部。",
        "",
        info
        + " 檔案輸入可用 UINT8 RGB 的 CHW 或 NCHW 陣列。逐批推論請用 .npy。輸出為新建的 .npz 檔。",
        "",
        f"以 Linux、{proof['gpu']}、PyTorch {proof['torch']}、Triton {proof['triton']} 和 NumPy 測試，圖片讀取另需 OpenCV。在此資料夾執行。",
        "",
        "```bash",
        "sha256sum --check --quiet SHA256SUMS",
        "python -B stream_infer.py --verify",
        "python -B stream_infer.py --verify-all --machine",
        f"python -B stream_infer.py --profile {name} --input rgb.npy --out result.npz --audit",
        f"python -B stream_infer.py --profile {name} --input rgb.npy --out batch.npz --graph --batch 8",
        "```",
        "",
        "同一批次大小會共用 CUDA Graph。最後不足整批時直接呼叫同一個整數模型。一次只跑一張圖時，建立圖的成本可能大於重播節省的時間。若由 Python 匯入，先在啟動獨立行程前設定 DISABLE_PTXAS_OPT=1，再用 stream_infer.load_model()。請使用建立時的裝置、執行緒與 CUDA 串流。",
        "",
    ]


def select(folder, profile):
    hashes = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        checksum, filename = line.split("  ", 1)
        if filename in hashes or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid manifest")
        hashes[filename] = checksum

    def checked(name):
        path = folder / name
        if path.resolve() != folder.resolve() / name:
            raise ValueError("Invalid source path")
        data = path.read_bytes()
        if digest(data) != hashes[name]:
            raise ValueError("Changed source file " + name)
        return data

    spec = json.loads(checked("fixtures.json"))
    default = spec["default"]
    profile = profile or default
    tag = spec["tag"]
    if tag not in ("m04", "s16") or profile not in spec["profiles"]:
        raise ValueError("Profile must be one of " + ", ".join(spec["profiles"]))
    selected = spec["profiles"][profile]
    key = selected["weight"]
    if any(not re.fullmatch(r"[a-z0-9_]+", name) for name in (key, profile)):
        raise ValueError("Invalid model or profile name")
    mode = selected["mode"]
    spec.update(
        default=profile,
        profiles={profile: selected},
        modes={} if mode == "base" else {mode: spec["modes"][mode]},
        files={key: spec["files"][key]},
    )
    files = {
        k: checked(k)
        for k in hashes
        if re.fullmatch(r"[a-zA-Z0-9_]+\.py", k) and k != "export_profile.py"
    }
    blob = "models/" + key + ".qms"
    files[blob] = checked(blob)
    if digest(files[blob]) != spec["files"][key] or "stream_infer.py" not in files:
        raise ValueError("Incomplete model")
    files["fixtures.json"] = (
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    body = "\n".join(usage(spec))
    extra = ""
    if tag == "s16":
        extra = "\n\n## 輸出\n" + spec["output_notes"]
    elif mode != "base":
        inputs, feature = spec["modes"][mode]
        extra = (
            "\n\n矩陣輸入使用 "
            + inputs
            + "，跨層特徵使用 "
            + (feature or "INT32")
            + "。"
        )
    files["README.md"] = (
        f"# {tag.upper()}　單一設定 {profile}\n\n"
        f"此包只包含 {profile}。權重、倍率與查表共 {len(files[blob]):,} bytes。\n\n"
        + body.strip()
        + extra.rstrip()
        + "\n"
    ).encode()
    files["SHA256SUMS"] = "".join(
        f"{digest(files[k])}  {k}\n" for k in sorted(files)
    ).encode()
    return tag + "-" + profile, files


def export(folder, profile, out):
    root, files = select(folder, profile)
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, content in sorted(files.items()):
            entry = ZipInfo(root + "/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry, content, compress_type=ZIP_DEFLATED, compresslevel=6
            )
    with ZipFile(buf) as archive:
        if len(archive.namelist()) != len(files) or any(
            archive.read(root + "/" + name) != data for name, data in files.items()
        ):
            raise ValueError("Incomplete archive")
    with out.open("xb") as dest:
        dest.write(buf.getbuffer())
    return root, digest(buf.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="Omit to export the default profile")
    parser.add_argument("--out", type=Path, required=True, help="New ZIP path")
    args = parser.parse_args()
    name, sha = export(ROOT, args.profile, args.out)
    print(name, sha, args.out)
