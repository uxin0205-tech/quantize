"""Publish the M04 compact weight set once, with separate integer activation profiles."""

from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from infer import digest as output_digest
from infer import example, network
from region_layout import ROOT as PROJECT
from region_layout import read, write

from .act_check import Crosscheck
from .act_choose import verify
from .act_formal import apply_input
from .act_range import cost as ranged_cost
from .act_range import verify as verify_range
from .act_range_check import RangeAudit
from .act_study import BASE, ROOT, all_regions, cost, reference
from .data import digest
from .m04_data import TAG, receipt
from .package import checksums, verify_bundle
from .precision import KERNELS, scenarios, single_pass

NAME = "m04-inputs"
OUT = PROJECT / "release_adaptive"
SOURCE = Path(__file__).resolve().parent


def profiles():
    choices = verify()
    ranges = verify_range()
    data = {
        **choices["chosen"],
        "a8": BASE,
        **{"range" + cap: k for cap, k in ranges["chosen"].items()},
    }
    baseline = {v: name for name, v in data.items()}
    for name, k in choices["peers"].items():
        if k not in baseline:
            data[name + "_std"] = k
            baseline[k] = name + "_std"
    for m in ("std4", "peak4", "std6", "peak6"):
        k = all_regions(m)
        if k not in baseline:
            data[m] = k
    return data


def storage(key):
    return ranged_cost(key) if "4g" in key else cost(key)


def witness(folder, key):
    ranged = "4g" in key
    audit = RangeAudit() if ranged else Crosscheck()
    sample = example(TAG)
    _, model = network(folder)
    pred = apply_input(model, key, audit)(sample)
    if ranged:
        n = len(audit.seen)
        sizes = audit.stats["bytes"]
        calls = audit.stats["calls"]
        tested = audit.stats["outputs"]
        peak = audit.largest
    else:
        n = len(audit.names)
        sizes = audit.counters["packed_bytes"] + 2 * audit.counters["scale_count"]
        calls = audit.counters["calls"]
        tested = audit.counters["product_outputs"]
        peak = audit.max_e
    if (
        (n, calls, tested) != (63, 78, 7010824)
        or sizes != storage(key)
        or model.counts[:, 0].any()
    ):
        raise ValueError(("Incomplete A4 / A6 test", key, n, calls, tested, sizes))
    sha = output_digest(pred)
    if key == BASE and sha != read(folder / "fixture.json")["output_sha256"]:
        raise ValueError("Unexpected baseline graph")
    return {
        "key": key,
        "operand_bytes": sizes,
        "largest_operand_bytes": peak,
        "matrix_outputs_checked": tested,
        "scans": model.counts.tolist(),
        "output_sha256": sha,
    }


@torch.inference_mode()
def prepare_profiles(folder):
    compiled = {}
    cache = {}
    tested = {}
    specs = {}
    batch = scenarios(TAG)
    for name, key in profiles().items():
        row = witness(folder, key)
        required = {"_scan_inputs", "_state", "_matmul"}
        if key == BASE:
            required = KERNELS[TAG]
        elif "4g" in key:
            required.update(("_pack_range", "_packed_depth", "_packed_product"))
        else:
            required.update(("_pack", "_packed_product"))
        result = single_pass(
            TAG,
            folder,
            batch,
            compiled,
            cache,
            customize=lambda net, k=key: apply_input(net, k),
            expected_first=row["output_sha256"],
            required=required,
        )
        if any(r[0] for r in result["scans"]):
            raise ValueError(("Unexpected extreme-input scan clip", name))
        tested[name] = result
        specs[name] = row
        print(
            "Checked",
            name,
            key,
            row["operand_bytes"],
            len(result["kernels"]),
            flush=True,
        )
    receipt(
        ROOT / "precision.json",
        {
            "cases": tested,
            "triton_cubin": compiled,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        },
    )
    return {"weights_sha256": reference()[0]["weights"], "settings": specs}


def guide(doc):
    lines = [
        "# M04 精簡權重的低位元輸入研究",
        "",
        "所有設定使用同一份 5／4／4／7 位元的 M04 精簡權重，位於 `weights/mixed`。不同之處為一般骨幹、SS2D、Transformer 和讀出所用的矩陣輸入編碼。預設 `balanced` 指 activation 的容量檔。原始輸入仍是 192 × 256 的 RGB 人物裁切。",
        "",
        "測試機為 RTX 5090，Python 3.11.15、PyTorch 2.7.1+cu128、Triton 3.3.1 與 NumPy 1.26.4。下表的累計量是單人所有 78 次參數矩陣呼叫產生的輸入碼與尺度，包含重複使用。單次最大值只計單一編碼輸入。兩者都排除原始 RGB、Q13 中間值、注意力內積、查表、SS2D 狀態及其餘緩衝區。GPU 記憶體和時間還會受其他運算影響。",
        "",
        "| --profile | 四區設定 | 累計 bytes | 單次最大 bytes |",
        "|---|---|---:|---:|",
    ]
    for name, row in doc["settings"].items():
        lines.append(
            f"| `{name}` | `{row['key']}` | {row['operand_bytes']:,} | {row['largest_operand_bytes']:,} |"
        )
    lines.extend(
        [
            "",
            "a8 沿用原始動態 INT8。std 代表對稱編碼。full、near、peak、far 把最小負碼用在不同大小的峰值，必要時翻轉有號尺度。4、6 為實際打包的位元。g 是通道分組上限，s 是尺度單位的二進位位移數，r 表示額外更新一次最小平方尺度。部署流程使用整數。尺度與 SS2D 狀態採 INT16，乘法、累加與部分定點暫存使用 INT32 或 INT64。權重位元不因選擇這些設定而改變。",
            "",
            "```bash",
            "sha256sum --check --quiet SHA256SUMS",
            "python -B activation_infer.py --verify-all",
            "python -B activation_infer.py --profile compact --input people.npy --out joints.npz --audit",
            "```",
            "",
            "驗證使用內建的整數影像。實際使用時準備 uint8、CHW 或 NCHW 的 RGB 陣列，輸出路徑不能已存在。xy 為 1/128 像素的 INT16，score 為 1/32768 單位的 INT16，selected 為 0 至 47 的 INT8 格號。使用 Python 可由 `activation_infer.load_model('balanced')` 取得模型和設定，輸入 NCHW CUDA uint8。直接執行原版 `infer.py` 只會使用 A8。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    out = OUT / NAME
    name = NAME + "-adaptive.zip"
    verify_bundle("m04", OUT)
    if not out.exists() and not (OUT / name).exists():
        with TemporaryDirectory(dir=OUT) as work:
            root = Path(work)
            folder = root / NAME
            folder.mkdir()
            for src in (OUT / TAG).glob("*.py"):
                copyfile(src, folder / src.name)
            for filename in (
                "activation_infer.py",
                "packed_activations.py",
                "activation_ranges.py",
            ):
                copyfile(SOURCE / filename, folder / filename)
            weights = folder / "weights" / "mixed"
            copytree(OUT / TAG / "weights" / "compact", weights)
            doc = prepare_profiles(weights)
            write(folder / "profiles.json", doc)
            (folder / "README.md").write_text(guide(doc))
            listing = "".join(
                f"{digest(f)}  {f.relative_to(folder)}\n"
                for f in sorted(folder.rglob("*"))
                if f.is_file()
            )
            (folder / "SHA256SUMS").write_text(listing)
            with ZipFile(
                root / name, "x", compression=ZIP_DEFLATED, compresslevel=6
            ) as archive:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        archive.write(f, f.relative_to(root))
            verify_bundle(NAME, root)
            folder.rename(out)
            (root / name).rename(OUT / name)
    if digest(out / "weights/mixed/weights.bin") != reference()[0]["weights"]:
        raise ValueError("Wrong packaged weights")
    if {
        k: v["key"] for k, v in read(out / "profiles.json")["settings"].items()
    } != profiles():
        raise ValueError("Wrong packaged profiles")
    print(name, verify_bundle(NAME, OUT))
    checksums(OUT)


if __name__ == "__main__":
    main()
