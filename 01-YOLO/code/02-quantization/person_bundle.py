"""Build and independently verify the single-class strict B1 release."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from adaptive import comparison_bundle, machine
from adaptive.package import verify_bundle
from adaptive.resident_build import edit
from adaptive.resident_measure import standalone
from adaptive.stream_decode import recover
from adaptive.stream_fit import prepare, read_model, stream

from .person import S, sample
from .protocol import OLD, PUB, read, sha, write
from .runtime import archive, members, stage, verify_tree


def scripts(parent):
    files = {
        p.name: p.read_bytes()
        for p in parent.glob("*.py")
        if p.name != "export_profile.py"
    }
    files["b1.py"] = Path(__file__).with_name("b1.py").read_bytes()
    files["machine.py"] = Path(machine.__file__).read_bytes()
    files["infer.py"] = edit(
        files["infer.py"].decode(), "(384, 640)", "(384, 672)"
    ).encode()
    inference = files["s16_integer.py"].decode()
    first = inference.index("    def head(self, levels, task):")
    if "from strict_div import coordinates" not in inference:
        raise ValueError("Strict division is required")
    files["s16_integer.py"] = (
        inference[:first]
        + """    def __call__(self, pixels):
        from b1 import forward
        return forward(self,pixels,coordinates)

    def check_geometry(self, pixels):
        from b1 import check_geometry
        check_geometry(self,self.trunk(pixels),coordinates)
"""
    ).encode()
    cli = files["stream_infer.py"].decode()
    cli = edit(cli, "choices=range(1, 17)", "choices=(1,)")
    cli = edit(
        cli,
        "    compiled = (",
        """    if graph or len(x)!=1:
        raise ValueError("Use B1 without graph capture for a variable-length detector")
    compiled = (""",
    )
    cli = edit(
        cli,
        "            y = evaluate(net, x, 1, graph)",
        "            y = evaluate(net, x, 1, graph)\n            net.check_geometry(x)",
    )
    files["stream_infer.py"] = cli.encode()
    return files


def build():
    verify_bundle("s16-stream", OLD)
    parent = OLD / "s16-stream"
    files = scripts(parent)
    docs = read(S / "reduction.json")
    control = read(S / "equivalence.json")
    meta = {
        "tag": "s16",
        "default": docs["default"],
        "input": control["shape"],
        "modes": {},
        "profiles": {},
        "files": {},
        "environment": read(parent / "fixtures.json")["environment"],
    }
    report = {}
    for name, entry in docs["models"].items():
        raw = S / "packed" / name
        if entry["sha256"] != sha(raw / "weights.bin"):
            raise ValueError("Weight drift")
        blob, stats = stream(prepare(raw), "fine")
        if recover(blob) != read_model(raw):
            raise ValueError("Failed to restore trimmed logits")
        files["models/" + name + ".qms"] = blob
        meta["profiles"][name] = {
            "weight": name,
            "mode": "base",
            "output_sha256": control["cases"][name]["fixture"],
            "scans": [],
        }
        meta["files"][name] = hashlib.sha256(blob).hexdigest()
        report[name] = stats
        print(name, len(blob), flush=True)
    files["fixtures.json"] = json.dumps(meta, indent=2).encode()
    files["README.md"] = (
        """# 第 06 組 S16 整數推論

每次輸入一張 UINT8、RGB、1 × 3 × 384 × 672 的影像。請沿用 system 的 rect640_rgb。執行時的人物數量不固定，請使用單張推論。分類頭只保留人物一類，依信心值穩定排序，保留門檻為 0.25 的所有位置。球和球棒依兩類分數先取候選，再依位置數量選擇局部或整層的框與端點運算。球的最低分數為 9012 / 32768，棒為 4916 / 32768。

detect 與 pose 都輸出 INT16，前四欄 xyxy 單位為 1/16 像素，第五欄信心值單位為 1/32768，第六欄為類別。pose 最後六欄分別為球棒兩端的 x、y、信心值，球的端點欄為零。座標尚未映回影片，也尚未做應用端的框擴張和球棒篩選。

```bash
sha256sum --quiet -c SHA256SUMS
python -B stream_infer.py --verify-all --machine
python -B stream_infer.py --input frame.npy --out prediction.npz --audit
```

可用的 --profile 參數為 """
        + "、".join(meta["profiles"])
        + "。預設讀取 "
        + meta["default"]
        + "。\n"
    ).encode()
    write(S / "encoding.json", report)
    print(stage(S / "runtime", files))


@torch.inference_mode()
def publish():
    folder = S / "runtime"
    verify_tree(folder)
    proof = read(S / "machine.json")
    with patch.object(comparison_bundle, "TAG", "s16"):
        comparison_bundle.verified_evidence(folder, sha(folder / "SHA256SUMS"), proof)
    expected = read(S / "equivalence.json")
    x, h = sample()
    if h != expected["inputs"]:
        raise ValueError("Different camera inputs")
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    with standalone(folder) as infer:
        cli = importlib.import_module("stream_infer")
        for name, ref in expected["cases"].items():
            with infer.IntegersOnly():
                model = cli.load_model(name, folder)
                values = [infer.digest(model(pixels)) for pixels in x.split(1)]
            if values != ref["frame_hashes"]:
                raise ValueError(("Packed implementation mismatch", name))
            print(name, len(values), "real frames matched", flush=True)
            del model
    files = {k: (folder / k).read_bytes() for k in members(folder) if k != "SHA256SUMS"}
    dest = PUB / "06-s16"
    stage(dest, files)
    result = archive(dest, dest.name)
    result.update(samples=len(x), inputs=h, kernels=len(proof["machine"]["binaries"]))
    write(S / "published.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "publish"))
    (build if p.parse_args().action == "build" else publish)()
