"""Live results for the 06 site experiment. Unfinished scores stay empty."""

import argparse

import numpy as np

from .ablation_analysis import DRAWS, SEED, motion, resample, stats
from .protocol import read, sha, write
from .site_plan import (
    ARMS,
    NEW,
    PARENT,
    PRIOR,
    SEEDS,
    SITE,
    TRIALS,
    folder,
    key,
    label,
    score_dir,
    training,
    validate,
)
from .system_catalog import save_text, write_csv
from .system_eval import HERE, LABELS, scoring


def rows():
    shared = {}
    archive = read(PRIOR / "encoding.json")
    crops = sha(HERE / "crops/compact/proof.json")
    for seed, arm in TRIALS:
        k = key(seed, arm)
        name = label(seed, arm)
        base = SITE if (seed, arm) in NEW else PRIOR
        row = {
            "id": name,
            "seed": seed,
            "method": arm,
            "key": k,
            "new_training": base == SITE,
        }
        if training(seed, arm).exists():
            receipt = read(training(seed, arm))
            detail = receipt["diagnostics"]
            sig = (
                receipt["input"],
                detail["fit"],
                detail["check"],
                detail["optimizer_steps"],
            )
            if (
                receipt["start"] != PARENT
                or receipt["key"] != k
                or receipt["mode"] != arm
                or shared.setdefault(seed, sig) != sig
                or detail["fit"] + detail["check"] != 2048
                or len(detail["epochs"]) != 9
            ):
                raise ValueError("Training budget or parent differs for " + name)
            row.update(
                input=sig[0],
                fit=sig[1],
                check=sig[2],
                steps=sig[3],
                epoch=detail["retained"],
            )
        for split in ("dev", "confirmation"):
            path = base / split / (k + ".json")
            if path.is_file():
                result = read(path)
                if (
                    result["data"] != read(PRIOR / split / (PARENT + ".json"))["data"]
                    or result["saturations"]
                ):
                    raise ValueError("Incompatible split")
                row[split] = result["metrics"]["AP"]
        path = score_dir(seed, arm) / "proof.json"
        if path.is_file():
            proof = read(path)
            if base == SITE:
                meta = read(folder(seed, arm) / "model.json")
                expected = meta["qms"]
            else:
                expected = archive[arm]["file_sha256"]
            s = proof["scores"]
            if (
                proof["qms"] != expected
                or proof["m04"] != name
                or proof["s16"] != "compact"
                or proof["inputs"] != crops
                or proof["batch"] != 1
                or proof["joint_group"] != 4
                or proof["with_fp_opcode"]
                or (s["images"], s["boxes"], s["box_threshold"]) != (5000, 10750, 0.25)
            ):
                raise ValueError("Unverified score for " + name)
            row.update(
                AP=s["AP"],
                F1=s["F1"],
                wrists=s["wrists"],
                m04_bytes=proof["bytes"],
                qms=proof["qms"],
                matches=proof["matches"],
            )
        yield row
    if len({record[0] for record in shared.values()}) != len(shared):
        raise ValueError("Duplicate training samples and order across seeds")


def display(n):
    return "—" if n is None else f"{n:.3f}"


def report():
    data = list(rows())
    path = SITE / "queue.json"
    q = read(path) if path.is_file() else {}
    status = q.get("note") or q.get("active") or "已排入清單"
    completed = sum("AP" in v for v in data)
    lines = [
        "# 3 位元姿態量化與選格實驗",
        "",
        q.get("updated", "") + "　" + status,
        "",
        "[執行進度](STATUS.md) · [工作清單](jobs.csv) · [逐組結果](scores.csv) · [實驗設定](plan.json) · [上一輪](../ablation/RESULTS.md)",
        "",
        f"目前 {completed} / 15 組有完整串接成績。種子 1221 的向量、等權、格心距離沿用已訓練的權重。其中等權組本輪補測完整串接。",
        "",
        "### 直接分開測量選格與回歸",
        "",
        "固定該版本的信心。只換選格時，用低位元模型在 W8 指定格子預測的座標。只換回歸時，用 W8 在低位元模型指定格子預測的座標。開發和確認集採標註人框，COCO 使用精簡版 YOLO。交叉輸出只供診斷。",
        "",
        "| 資料 | 3 位元模型 | 原本 AP | 只換選格 | 只換回歸 | 都換 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split, title in [("dev", "開發"), ("confirmation", "確認"), ("coco", "COCO")]:
        p = SITE / "diagnostics" / (split + ".json")
        for model, desc in [("parent", "訓練前"), ("vector", "向量訓練後")]:
            scores = read(p)["models"][model]["scores"] if p.is_file() else {}
            cells = [
                display(scores.get(k, {}).get("AP"))
                for k in ("original", "site", "regression", "both")
            ]
            lines.append(f"| {title} | {desc} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### 可獨立推論的模型",
        "",
        "同一種子共用資料及訓練預算。開發與確認欄只供同欄比較。串接 Pose AP 使用 5,000 張 COCO 影像和 10,750 個精簡版 YOLO 人框，與原版 70.941 同一套評分。",
        "",
        "| 種子 | 方法 | 訓練步數 | 保留輪次 | 開發 AP | 確認 AP | 串接 Pose AP | 手腕 PCK | M04 MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data:
        cells = [display(r.get(k)) for k in ("dev", "confirmation", "AP", "wrists")]
        cells.append(display(r["m04_bytes"] / 1e6) if "m04_bytes" in r else "—")
        lines.append(
            f"| {r['seed']} | {ARMS[r['method']]} | {r.get('steps', '—')} | {r.get('epoch', '—')} | "
            + " | ".join(cells)
            + " |"
        )
    for name in ("diagnostic_effects", "effects"):
        path = SITE / (name + ".md")
        if path.is_file():
            lines += ["", path.read_text()]
    names = [
        "id",
        "seed",
        "method",
        "key",
        "new_training",
        "input",
        "fit",
        "check",
        "steps",
        "epoch",
        "dev",
        "confirmation",
        "AP",
        "F1",
        "wrists",
        "m04_bytes",
        "qms",
        "matches",
    ]
    write_csv(SITE / "scores.csv", names, [[r.get(k) for k in names] for r in data])
    save_text(SITE / "RESULTS.md", "\n".join(lines) + "\n")


def differences(points):
    out = {}
    for control in ARMS:
        if control == "decoded":
            continue
        pair = np.stack(
            [points[seed, "decoded"] - points[seed, control] for seed in SEEDS]
        )
        diff = stats(pair.mean(axis=0), True)
        diff["seeds"] = pair[:, 0, 0].tolist()
        diff["seed_sd"] = float(pair[:, 0, 0].std(ddof=1))
        out[control] = diff
    return out


def interval(v):
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


def compare():
    data = list(rows())
    points = {}
    weighted = scoring()[1].weighted_ap
    for row in data:
        seed, arm = row["seed"], row["method"]
        name = "compact-" + row["id"]
        img, gt, obs, proof = resample(name, weighted, cache_dir=SITE / "draws")
        if not points:
            images, truth = img, gt
        np.testing.assert_array_equal(images, img)
        np.testing.assert_array_equal(truth, gt)
        if row["matches"] != proof or row["AP"] != obs[0, 0]:
            raise ValueError(name)
        row.update(motion(score_dir(seed, arm)))
        points[seed, arm] = obs
        print(name, obs[0], flush=True)
    effects = differences(points)
    lines = [
        "### 回歸座標距離與其他訓練方式的差異",
        "",
        "各列用回歸座標距離減去該對照組。標準差以三個種子的 AP 差計算。平均差的區間用同一批影像配對重抽 10,000 次，四項 AP 比較各使用 98.75% 區間。區間只反映這些固定模型的影像變異。",
        "",
        "| 對照 | 1221 | 1222 | 1223 | 平均 AP 差 | 種子標準差 | 98.75% 區間 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, d in effects.items():
        v = d["AP"]
        scores = " | ".join(f"{x:+.3f}" for x in d["seeds"])
        lines.append(
            f"| {ARMS[arm]} | {scores} | {v['difference']:+.3f} | {d['seed_sd']:.3f} | {interval(v['CI98.75'])} |"
        )
    lines += [
        "",
        "依事先設定，判斷是否值得擴到 4 位元時，先看能否同時超過格心距離與向量兩組，且兩者的校正區間下限均高於 0。其他兩列協助判讀加權與錯位。",
    ]
    advance = all(effects[k]["AP"]["CI98.75"][0] > 0 for k in ("spatial", "vector"))
    lines += [
        "",
        "**"
        + (
            "已達擴展檢查條件，建議另做 4 位元驗證。"
            if advance
            else "未達擴展檢查條件，保留 3 位元結果，暫不擴到 4 位元。"
        )
        + "**",
    ]
    save_text(SITE / "effects.md", "\n".join(lines) + "\n")
    write(
        SITE / "effects.json",
        {
            "models": data,
            "effects": effects,
            "seed": SEED,
            "draws": DRAWS,
            "plan": sha(SITE / "plan.json"),
            "advance": advance,
        },
    )


def diagnostic_effects():
    from .system_stats import SEED as diagnostic_seed
    from .thesis_draws import verify, weights

    root = SITE / "diagnostics"
    d = read(root / "coco.json")
    images = sorted(x["id"] for x in read(LABELS)["images"])
    samples = weights()
    weighted = scoring()[1].weighted_ap
    lines = [
        "### 固定信心後的 COCO 配對差值",
        "",
        "固定同一批人框，逐圖配對重抽 1,000 次，列探索性 95% 區間。交互作用為都換減兩個單換再加原本的分數。",
        "",
        "| 3 位元模型 | 介入方式 | AP 差 | 95% 區間 | 手腕 PCK 差 |",
        "|---|---|---:|---:|---:|",
    ]
    output = {}
    for name, labelname in [("parent", "訓練前"), ("vector", "向量訓練後")]:
        samples_by_arm = {}
        for arm in ("original", "site", "regression", "both"):
            folder = (
                HERE / "scores" / ("compact-" + name)
                if arm == "original"
                else root / "coco" / (name + "-" + arm)
            )
            table, info = verify(folder, weighted, images)
            if not samples_by_arm:
                truth = table["gt"]
            np.testing.assert_array_equal(table["gt"], truth)
            if info["result"] != d["models"][name]["scores"][arm]:
                raise ValueError(folder)
            samples_by_arm[arm] = np.r_[
                info["result"]["AP"], [weighted(table, w) for w in samples]
            ]
        x, y, z, t = samples_by_arm.values()
        output[name] = {}
        for arm, title, diff in [
            ("site", "只換選格", y - x),
            ("regression", "只換回歸", z - x),
            ("both", "都換", t - x),
            ("interaction", "交互作用", t - y - z + x),
        ]:
            ci = np.quantile(diff[1:], [0.025, 0.975]).tolist()
            p = d["models"][name]["scores"]
            delta = (
                None
                if arm == "interaction"
                else p[arm]["wrists"] - p["original"]["wrists"]
            )
            output[name][arm] = {"AP": float(diff[0]), "CI95": ci, "wrists": delta}
            wrist = "—" if delta is None else f"{delta:+.3f}"
            lines.append(
                f"| {labelname} | {title} | {diff[0]:+.3f} | {interval(ci)} | {wrist} |"
            )
    save_text(SITE / "diagnostic_effects.md", "\n".join(lines) + "\n")
    write(
        SITE / "diagnostic_effects.json",
        {
            "draws": len(samples),
            "seed": diagnostic_seed,
            "effects": output,
            "input": sha(root / "coco.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("compare", "diagnostics", "report"))
    a = p.parse_args()
    validate()
    if a.action == "compare":
        compare()
    elif a.action == "diagnostics":
        diagnostic_effects()
    else:
        report()
