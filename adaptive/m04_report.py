"""Reconcile paired AP, separate transfer measures, and M04 development selection."""

import numpy as np

from bitstorage import load_fields
from region_layout import home, read

from .data import digest
from .dev import BASE
from .m04_choose import matched, verify
from .m04_external import experiments
from .m04_paired import contrasts
from .selection import widths

DEFINITIONS = [
    ["W / C", "一般均勻取整、固定倍率的組內相關性校正"],
    ["LSQ / SD4 / LSSD4", "原 YOLO 的可學尺度均勻碼、固定與可學尺度 SD4"],
    ["EXACT / PAPER / FILTER", "整張量最優、原文近似及逐輸出三元碼"],
    ["E / L / B", "重學 LSQ 尺度，依序採對角、組內相關及跨群組再修正"],
    ["J / H", "聯合更新均勻碼與倍率，H 再做跨群組校正"],
    ["N / T", "依各區權重分布學習非均勻碼，T 再做跨群組校正"],
    ["A / P", "同 T，分別只用增強或原始人物裁切"],
    ["F / R", "依特徵加權的非均勻碼、權重錯位對照"],
    ["G / V", "依特徵加權的均勻碼、權重錯位對照"],
    ["Q / I / K", "按 Q、K、V 用途校準，I 只動 QKV，K 用均勻碼"],
    ["U / D / S", "SS2D 的等量更新、單步敏感度與跨時間敏感度"],
    ["O / M", "跨時間項的權重分別為 35% 與 95%，S 採 70%"],
    ["T16G3 等", "G 前是群組上限，G 後是權重位元。W、C、H 也採相同標示"],
    ["Y、YR / Z、ZB", "以 W8 教師校正讀出向量或 Transformer 殘差連接"],
    ["LT / TB", "讀出整數碼局部訓練、從讀出反推 Transformer 倍率"],
    [
        "SS",
        "SS2D 分支倍率訓練。C、D 只動方向，O 只動輸出，J、L 都動。D、L 切斷後續梯度",
    ],
    [
        "QA、QB、QC",
        "從原始 RGB 校準前三區倍率。尾碼 B、S、T 對應一般骨幹、SS2D、Transformer",
    ],
    ["QA 的 V、M、R", "依次為向量目標、加權選格與僅限當步的反向傳播。讀出區固定 W8"],
    ["QB 的 P、V", "擴至 8,192 人後固定更新次數或使用完整校準池。兩者都用向量目標"],
    ["QC 的 V", "沿用 QA 的向量目標與 2,048 人校準池，分別調整六種其他位元或分組配置"],
]


def uniform_peers(bank, dev):
    result = {}
    for k in dev:
        if 2 in widths(bank, k):
            continue
        w = matched(bank, k, "w")
        if w in dev:
            result[k] = w
    return result


def verify_coco(out, lock):
    pairs = out["paired"]
    formal = out["formal"]
    if set(pairs["ap_points"]) != set(formal) or any(
        abs(v - formal[k]["AP"]) > 1e-8 for k, v in pairs["ap_points"].items()
    ):
        raise ValueError("Wrong resampling point estimates")
    for name, (a, b) in contrasts(lock).items():
        row = pairs["differences"][name]
        if (row["candidate"], row["control"]) != (a, b) or abs(
            formal[a]["AP"] - formal[b]["AP"] - row["difference"]
        ) > 1e-8:
            raise ValueError(("Unexpected contrast", name))
    for k, row in formal.items():
        prior = home("m04") / "formal" / k / "coco" / "scores.json"
        if k == BASE:
            prior = home("m04").parent / "val_integer/scores.json"
        if prior.is_file():
            scores = read(prior)["results"]["scores"]
            if any(
                abs(scores[q] - row[name]) > 1e-7
                for name, q in (
                    ("AP", "AP"),
                    ("AP50", "AP .5"),
                    ("AP75", "AP .75"),
                    ("AP_M", "AP (M)"),
                    ("AP_L", "AP (L)"),
                )
            ):
                raise ValueError(("Historical result differs", k))
        if row["saturations"]:
            raise ValueError(("SS2D saturation requires review", k))


def transfers(root, lock):
    cases = experiments(lock)
    records = {}
    for split in ("video", "val", "test"):
        directory = root / ("transfer_" + split)
        doc = read(directory / "results.json")
        if (
            doc["prediction_digest"] != digest(directory / "predictions.npz")
            or list(doc["scan_saturations_updates"]) != cases
        ):
            raise ValueError("Missing transfer run or changed output")
        for k in cases:
            rows = doc["scan_saturations_updates"][k]
            if (
                sum(r[0] for r in rows)
                or sum(r[1] for r in rows) != doc["people"] * 847872
            ):
                raise ValueError(("Incomplete or saturated transfer", split, k))
        if split != "video":
            for g in doc["groups"].values():
                if set(g["scores"]) != set(cases):
                    raise ValueError("Missing transfer scores")
                for k, row in g["scores"].items():
                    delta = row["PCK10"] - g["scores"][BASE]["PCK10"]
                    if (
                        abs(delta - row["delta10"]) > 1e-7
                        or abs(
                            100 * (row["gained"] - row["lost"]) / g["points"] - delta
                        )
                        > 1e-7
                    ):
                        raise ArithmeticError((split, k))
        records[split] = doc
    return records


def compare_fields(bank, lock):
    """Match scale locations, and verify multiplier-only training in the final files."""
    from .m04_reference import KEYS
    from .storage import blocks

    def read_fields(key):
        path = bank.root / "packed" / key
        return blocks(load_fields(path, read(path / "index.json")))

    for tier, row in lock["chosen"].items():
        target = read_fields(row["key"])
        for key in [lock["controls"][tier], lock["comparisons"][tier]["correlated"]]:
            other = read_fields(key)
            for k in bank.matrices:
                if target[k]["mult"].shape != other[k]["mult"].shape:
                    raise ValueError(("Different groups in comparison", tier, k))

    records = {}
    for key in lock["formal_keys"]:
        candidate = key.split("_")
        recipe = bank.info(candidate[0]).get("recipe", {})
        if not recipe.get("groups"):
            continue
        parent = recipe["student"]
        if parent not in lock["records"] or recipe["groups"] != candidate[:3]:
            raise ValueError(("Missing paired parent or incomplete model", key))
        src = read_fields(parent)
        dst = read_fields(key)
        counts = {z: {"changed": 0, "total": 0} for z in bank.counts}
        if set(src) != set(dst):
            raise ValueError("Different parameter set")
        for k in src:
            if src[k].keys() != dst[k].keys():
                raise ValueError("Different fields")
            for field, v in src[k].items():
                other = dst[k][field]
                if other.dtype != v.dtype or other.shape != v.shape:
                    raise ValueError("Quantizer representation changed")
                if k in bank.matrices and field == "mult":
                    z = bank.matrices[k]
                    counts[z]["total"] += v.size
                    counts[z]["changed"] += int((other != v).sum())
                elif not np.array_equal(other, v):
                    raise ValueError(("Only multipliers can change", k, field))
        if counts["readout"]["changed"]:
            raise ValueError("Changed readout")
        for z in ("backbone", "ss2d", "transformer"):
            diag = read(
                bank.store / lock["records"][key]["policy"][z] / "diagnostics.json"
            )
            if counts[z] != {"changed": diag["changed"], "total": diag["eligible"]}:
                raise ValueError("Saved offsets differ from training diagnostics")
        records[key] = {"parent": parent, "multipliers": counts}
    for variant, key in KEYS.items():
        from region_layout import ROOT

        if (
            digest(ROOT / "release_adaptive/m04-3338/weights" / variant / "weights.bin")
            != lock["records"][key]["payload_sha256"]
        ):
            raise ValueError("Wrong comparison weights")
    return records


def holdback(root):
    """Distinguish scale-training holdback from the independent evaluation splits."""
    small = read(root / "fit_1221_2048_plain.json")
    big = read(root / "fit_1221_8192_plain.json")
    if any(small[k] != big[k][:2048] for k in ("ids", "image_ids")):
        raise ValueError("Scale training holdback changed between pools")
    images = small["image_ids"]
    train_images = set(images[: len(images) * 3 // 4])
    held = set(images) - train_images
    labels = {
        person for person, img in zip(small["ids"], images, strict=True) if img in held
    }
    pools = {}
    for src in (small, big):
        fit = sum(img not in held for img in src["image_ids"])
        pools[str(src["crops"])] = {
            "fit": fit,
            "additional_excluded": len(src["image_ids"]) - fit - len(labels),
        }
    prior = {}
    seen = set()
    for path in ("fit_1219_128_aug", "fit_1220_384_plain"):
        data = read(root / (path + ".json"))
        same = held.intersection(data["image_ids"])
        seen.update(same)
        prior[path] = {
            "images": len(same),
            "people": len(labels.intersection(data["ids"])),
        }
    for tag, size in (("qa0vb", 2048), ("qb0pb", 8192), ("qb0vb", 8192)):
        curve = read(root / "bank" / tag / "diagnostics.json")
        if (curve["fit"], curve["check"]) != (pools[str(size)]["fit"], len(labels)):
            raise ValueError("Holdback differs from QAT log")
    return {
        "images": len(held),
        "people": len(labels),
        "scale_training": pools,
        "earlier_calibration_overlap": prior,
        "images_seen_in_earlier_calibration": len(seen),
    }


def extras(bank, out):
    lock = verify(bank)
    verify_coco(out, lock)
    root = bank.root
    diagnostics = {}
    for path in sorted((root / "bank").glob("*/diagnostics.json")):
        k = path.parent.name
        if k in out["methods"] and "student" in out["methods"][k].get("recipe", {}):
            diagnostics[k] = read(path)
    out.update(
        definitions=DEFINITIONS,
        scale_training_holdback=holdback(root),
        scale_changes=compare_fields(bank, lock),
        selection_cases=read(root / "finalists.json")["tiers"],
        uniform_peers=uniform_peers(bank, out["development"]),
        transfer=transfers(root, lock),
        temporal=read(root / "temporal/summary.json"),
        probe=read(root / "probe.json"),
        repairs=diagnostics,
        trials={
            p.stem.removeprefix("trials_"): read(p)
            for p in sorted(root.glob("trials_*.json"))
        },
    )
    if any(
        out["uniform_peers"][v] != out["controls"][k] for k, v in out["chosen"].items()
    ):
        raise ValueError("Unmatched uniform control")


def interactive(out):
    src = out["transfer"]
    return {
        "definitions": out["definitions"],
        "peers": out["uniform_peers"],
        "uncertainty": list(out["paired"]["differences"].values()),
        "crowd": {s: src[s]["groups"] for s in ("val", "test")},
        "video": src["video"]["drift"]["w8"],
        "examples": {k: row["examples"] for k, row in src.items()},
        "selection_size": out["selection"]["confirmation"],
    }
