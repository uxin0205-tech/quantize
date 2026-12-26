"""Pack the locked feature formats with the compact resident integer model."""

import hashlib
import importlib
from collections import Counter
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from triton.runtime.jit import JITFunction

from infer import IntegersOnly, example
from infer import digest as output_digest
from region_layout import read, write

from .act_package import OUT
from .act_study import all_regions
from .data import digest
from .m04_data import TAG, receipt
from .narrow_codec import MODES
from .narrow_m04 import Narrow
from .narrow_probe import ROOT, compact, verified
from .narrow_study import ORIGINAL, records, verify
from .package import checksums, verify_bundle
from .precision import KERNELS, intermediate, scenarios
from .resident_measure import real_batch, recorded, standalone

NAME = "m04-narrow"
SOURCE = Path(__file__).parent


def profiles(plan):
    settings = {mode: all_regions(mode) for mode in MODES}
    for cap, v in plan["chosen"].items():
        k = "cap" + cap.replace(".", "_")
        if v not in settings.values():
            settings[k] = v
        ctrl = plan["peers"][cap]
        if ctrl not in settings.values():
            settings[k + "_g16"] = ctrl
    settings[ORIGINAL] = ORIGINAL
    if set(settings.values()) != set(plan["finalists"]):
        raise ValueError("Incomplete feature package")
    return settings


def reference(k):
    model = compact()
    return model if k == ORIGINAL else Narrow(model, k)


def guide(doc):
    rows = []
    for name, v in doc["settings"].items():
        fields = v["key"].replace("_", " / ") if name != ORIGINAL else "原始 Q13"
        rows.append(f"| `{name}` | {fields} | {v['bytes']:,} |")
    return (
        """# M04 跨層特徵與壓縮權重

使用同一份 F5／F4／F4／P7 精簡權重。rANS 在 CPU 無損還原位元串。CUDA 運算時壓縮的矩陣碼保留在顯存，矩陣乘法輸入為分組 INT8。測試環境為 Linux、RTX 5090、PyTorch 2.7.1+cu128、Triton 3.3.1 與 NumPy。

```bash
sha256sum --quiet --check SHA256SUMS
python -B narrow_infer.py --verify-all
python -B narrow_infer.py --profile switch --input people.npy --out joints.npz --audit
```

輸入為已裁切對齊的人物 RGB，uint8 的 N × 3 × 256 × 192 或 3 × 256 × 192，載入影像檔時另需 OpenCV。請指定未存在的輸出檔案。xy 是 1/128 像素單位的 INT16，score 是 1/32768 單位的 INT16，selected 為 0 到 47 的 INT8 格號。Python 可使用 `narrow_infer.load_model("switch")` 取得模型和設定。

G32 每組共用一個整數步長。G16 將每 32 個連續值分成兩半。Peak 可以抽出最高峰。Switch 在拆兩半與抽峰間依平方誤差選擇。後三者都用 32 個 INT8 加 2 個 INT16。Wide 的 32 個 INT16 共用一個移位數。compact 是原始精簡版的對照。各區固定一種表示。

下表計算一個人的 164 次跨層寫入總量，含步長和尾段欄位。compact 一列是用相同邊界計算的 Q13 INT32 等值大小。此數字不代表顯存尖峰或實際 DRAM 流量。模型沒有浮點運算，重建、層內暫存、偏差對齊及累加仍可用 INT32 或 INT64。

| 設定 | 一般骨幹 / SS2D / Transformer / 讀出 | 跨層 bytes |
|---|---|---:|
"""
        + "\n".join(rows)
        + "\n"
    )


def fixture(plan):
    sample = example(TAG)
    dev = records("dev", plan["finalists"])
    settings = {}
    for name, k in profiles(plan).items():
        with IntegersOnly():
            model = reference(k)
            y = model(sample)
        settings[name] = {
            "key": k,
            "bytes": dev[k]["layout"]["boundary_bytes"],
            "scans": model.counts.tolist(),
            "output_types": {f: str(v.dtype) for f, v in y.items()},
            "output_sha256": output_digest(y),
        }
    return settings


def load(folder, name):
    with standalone(folder):
        model, d = importlib.import_module("narrow_infer").load_model(name, folder)
    return model, d


def compare(folder, name, k, x, compiled, cache, probe):
    ref = reference(k)
    used = set()
    calls = Counter()
    old = JITFunction.run

    def trace(f, *args, **kwargs):
        kernel = old(f, *args, **kwargs)
        if not kwargs["warmup"]:
            if kernel.hash not in cache:
                sig = hashlib.sha256(kernel.asm["cubin"]).hexdigest()
                if sig not in compiled:
                    compiled[sig] = intermediate(kernel.asm, f.__name__)
                cache[kernel.hash] = sig
            used.add(cache[kernel.hash])
            calls[f.__name__] += 1
        return kernel

    with IntegersOnly() as guard:
        model, row = load(folder, name)
        if row["key"] != k:
            raise ValueError("Different configuration")
        source, replica = (ref, model) if k == ORIGINAL else (ref.net, model.net)
        with recorded(source) as a, recorded(replica) as b:
            expected = ref(x)
            with patch.object(JITFunction, "run", trace):
                actual = model(x)
        for (s, u), (t, v) in zip(a, b, strict=True):
            if s != t or u.dtype != v.dtype or not torch.equal(u, v):
                raise ValueError(("Mismatched product", s, t))
        if (
            len(a) != 78
            or not torch.equal(model.counts, ref.counts)
            or model.counts[:, 0].any()
        ):
            raise ValueError("Unexpected scan or product count")
        observed = output_digest(actual)
        if (
            observed != output_digest(expected)
            or output_digest({f: y[:1] for f, y in actual.items()})
            != row["output_sha256"]
        ):
            raise ValueError("Standalone model has different output")
        if name in MODES and observed != probe["cost"][name]["out"]:
            raise ValueError("Different from probe")
        if (
            not KERNELS[TAG].issubset(calls)
            or k != ORIGINAL
            and calls["_narrow_store"] != len(probe["inventory"])
        ):
            raise ValueError(("Incomplete feature writes", calls))
    return {
        "key": k,
        "outputs": observed,
        "real": output_digest({n: t[4:] for n, t in actual.items()}),
        "torch_types": sorted(guard.types),
        "torch_ops": guard.ops,
        "scans": model.counts.tolist(),
        "calls": dict(calls),
        "products": len(a),
        "elements": sum(u.numel() for _, u in a),
        "kernels": sorted(used),
    }


def stage(folder, plan):
    src = OUT / "m04-resident"
    verify_bundle(src.name, OUT)
    folder.mkdir()
    for f in (
        "infer.py",
        "m04_integer.py",
        "integer_ops.py",
        "e1_decode.py",
        "resident_codec.py",
        "ans_decoder.py",
        "bitstorage.py",
    ):
        copyfile(src / f, folder / f)
    for f in ("narrow_codec.py", "narrow_m04.py", "narrow_infer.py"):
        copyfile(SOURCE / f, folder / f)
    copytree(src / "weights/compact", folder / "weights/compact")
    doc = {
        "model": TAG,
        "weight_sha256": digest(folder / "weights/compact/weights.ans"),
        "settings": fixture(plan),
    }
    write(folder / "profiles.json", doc)
    (folder / "README.md").write_text(guide(doc))
    files = [v for v in sorted(folder.rglob("*")) if v.is_file()]
    (folder / "SHA256SUMS").write_text(
        "".join(f"{digest(v)}  {v.relative_to(folder)}\n" for v in files)
    )


@torch.inference_mode()
def main():
    plan = verify()
    probe = verified()
    zipname = NAME + "-adaptive.zip"
    if not (OUT / NAME).exists() and not (OUT / zipname).exists():
        rgb, sha = real_batch(TAG)
        if sha != probe["rgb"]:
            raise ValueError("Changed real crops")
        x = torch.cat([scenarios(TAG), rgb])
        with TemporaryDirectory(dir=OUT) as tmp:
            root = Path(tmp)
            folder = root / NAME
            stage(folder, plan)
            cases, compiled, cache = {}, {}, {}
            for label, k in profiles(plan).items():
                r = compare(folder, label, k, x, compiled, cache, probe)
                cases[label] = r
                print(
                    "Verified",
                    label,
                    r["elements"],
                    r["calls"].get("_narrow_store", 0),
                    flush=True,
                )
            with ZipFile(
                root / zipname, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as z:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(root))
            verify_bundle(NAME, root)
            receipt(
                ROOT / "verified.json",
                {
                    "manifest": digest(folder / "SHA256SUMS"),
                    "lock": digest(ROOT / "locked.json"),
                    "rgb": sha,
                    "batch": len(x),
                    "cases": cases,
                    "triton_cubin": compiled,
                },
            )
            folder.rename(OUT / NAME)
            (root / zipname).rename(OUT / zipname)
    if read(ROOT / "verified.json")["manifest"] != digest(OUT / NAME / "SHA256SUMS"):
        raise ValueError("Manifest differs from audit")
    print(zipname, verify_bundle(NAME, OUT))
    checksums(OUT)


if __name__ == "__main__":
    main()
