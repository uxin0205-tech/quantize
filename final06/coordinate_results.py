"""Paired B1 metrics, exact same-site displacement and an incremental study log."""

import argparse

import numpy as np

from . import site_plan as prev
from .ablation_analysis import DRAWS, SEED, resample, stats
from .coordinate_plan import (
    ARMS,
    CONTROLS,
    OUT,
    PARENT,
    SEEDS,
    SIGMAS,
    folder,
    inputs,
    key,
    label,
    score_dir,
    training,
    validate,
)
from .protocol import read, sha, write
from .site_results import display, interval
from .site_results import rows as prior_rows
from .system_catalog import rows as csv_rows
from .system_catalog import save_text, write_csv
from .system_eval import HERE, scoring
from .thesis_replay import load_pose


def metrics(seed, arm, row, qms):
    path = score_dir(seed, arm) / "proof.json"
    if not path.is_file():
        return
    p = read(path)
    s = p["scores"]
    if (
        p["m04"] != row["id"]
        or p["s16"] != "compact"
        or p["qms"] != qms
        or p["inputs"] != sha(HERE / "crops/compact/proof.json")
        or (p["batch"], p["joint_group"], p["with_fp_opcode"]) != (1, 4, 0)
        or (s["images"], s["boxes"], s["box_threshold"]) != (5000, 10750, 0.25)
    ):
        raise ValueError("Different scoring protocol for " + row["id"])
    row.update({k: s[k] for k in ("AP", "AP75", "AP_M", "AP_L", "F1", "wrists")})
    row.update(qms=qms, m04_bytes=p["bytes"], matches=p["matches"])


def rows():
    controls = {
        (r["seed"], r["method"]): r for r in prior_rows() if r["method"] in CONTROLS
    }
    for arm in (*CONTROLS, *ARMS):
        for seed in SEEDS:
            if arm in CONTROLS:
                row = controls[seed, arm]
                metrics(seed, arm, row, row["qms"])
                yield row
                continue
            row = {
                "id": label(seed, arm),
                "seed": seed,
                "method": arm,
                "key": key(seed, arm),
            }
            if training(seed, arm).is_file():
                rec = read(training(seed, arm))
                d = rec["diagnostics"]
                control = controls[seed, "vector"]
                if (
                    rec["start"] != PARENT
                    or rec["key"] != row["key"]
                    or rec["plan"] != sha(OUT / "plan.json")
                    or rec["calibration"] != sha(inputs(seed))
                    or rec["input"] != control["input"]
                    or d["optimizer_steps"] != control["steps"]
                    or d["fit"] != control["fit"]
                    or d["check"] != control["check"]
                ):
                    raise ValueError("Training method changed")
                row.update(
                    epoch=d["retained"],
                    steps=d["optimizer_steps"],
                    coefficient=rec["lambda"],
                    input=rec["input"],
                    fit=d["fit"],
                    check=d["check"],
                )
            for split in ("dev", "confirmation"):
                path = OUT / split / (row["key"] + ".json")
                if path.exists():
                    r = read(path)
                    if (
                        r["saturations"]
                        or r["data"]
                        != read(prev.PRIOR / split / (PARENT + ".json"))["data"]
                    ):
                        raise ValueError("Wrong data or saturation")
                    row[split] = r["metrics"]["AP"]
            model = folder(seed, arm) / "model.json"
            if model.exists():
                meta = read(model)
                row["m04_bytes"] = meta["bytes"]
                metrics(seed, arm, row, meta["qms"])
            yield row


def read_pixels(path, proof, saved, geom):
    """Check the archived Q7 predictions against the coordinates used by COCO."""
    pieces = []
    for file in sorted((path / "chunks").glob("*.json")):
        record = read(file)
        chunk = file.with_suffix(".npz")
        if (
            record["sha256"] != sha(chunk)
            or record["offset"] != sum(map(len, pieces))
            or any(proof[k] != v for k, v in record["identity"].items())
        ):
            raise ValueError("Invalid integer chunk")
        with np.load(chunk, allow_pickle=False) as data:
            pieces.append(data["xy"])
    xy = np.concatenate(pieces)
    if xy.dtype != np.int16 or xy.shape != (10750, 17, 2):
        raise ValueError("Missing integer outputs")
    scale = geom["scale"][:, None]
    decoded = (
        xy.astype(np.float32) / 128 / (192, 256) * scale
        + geom["center"][:, None]
        - 0.5 * scale
    )
    np.testing.assert_array_equal(decoded.astype(np.float32), saved["kp"][..., :2])
    return xy


def initial_controls():
    """Before GPU handoff, use existing output pairs only where both chose the same site."""
    ref, proof = load_pose("w8")
    path = HERE / "crops/compact/geometry.npz"
    if sha(path) != read(path.with_name("proof.json"))["geometry"]:
        raise ValueError("Changed geometry")
    with np.load(path, allow_pickle=False) as f:
        geom = dict(f)
    base = read_pixels(HERE / "scores/compact-w8", proof, ref, geom)
    lines = []
    for arm in CONTROLS:
        for seed in SEEDS:
            folder = score_dir(seed, arm)
            data, p = load_pose(label(seed, arm))
            if p["inputs"] != proof["inputs"]:
                raise ValueError("Detector changed")
            pred = read_pixels(folder, p, data, geom)
            err = np.linalg.norm((pred.astype(float) - base) / 128, axis=-1)
            same = data["selected"] == ref["selected"]
            joints = list(csv_rows(folder / "s16-m04-joints.csv"))[:17]
            for name, distances, mask in [
                ("all", err, same),
                *(
                    (row["joint"], err[:, i], same[:, i])
                    for i, row in enumerate(joints)
                ),
            ]:
                lines.append(
                    [
                        seed,
                        arm,
                        name,
                        mask.size,
                        int(mask.sum()),
                        100 * mask.mean(),
                        distances[mask].mean(),
                        np.quantile(distances[mask], 0.9),
                    ]
                )
    write_csv(
        OUT / "initial.csv",
        [
            "seed",
            "arm",
            "joint",
            "total",
            "agreed",
            "agreed_pct",
            "mean_px_agreed",
            "p90_px_agreed",
        ],
        lines,
    )


def inspect_scores(arm):
    """Always compare at the student's selected cell, including changed cells."""
    grid_proof = read(OUT / "coco/w8.json")
    path = OUT / "coco/w8.npz"
    ref, p = load_pose("w8")
    if (
        grid_proof["table"] != sha(path)
        or grid_proof["outputs"] != p["outputs"]
        or grid_proof["inputs"] != p["inputs"]
        or grid_proof["plan"] != sha(OUT / "plan.json")
    ):
        raise ValueError("W8 evidence changed")
    with np.load(path, allow_pickle=False) as f:
        grid = f["grid"]
    geometry = HERE / "crops/compact/geometry.npz"
    if sha(geometry) != read(geometry.with_name("proof.json"))["geometry"]:
        raise ValueError("Changed detector geometry")
    with np.load(geometry, allow_pickle=False) as f:
        geom = dict(f)
    rows = {}
    for seed in SEEDS:
        name = label(seed, arm)
        saved, proof = load_pose(name)
        if proof["inputs"] != p["inputs"]:
            raise ValueError("Different detector boxes")
        for k in ("ids", "bbox", "score", "area"):
            np.testing.assert_array_equal(saved[k], geom[k])
        selected = saved["selected"]
        target = np.take_along_axis(grid, selected[..., None, None], axis=2).squeeze(2)
        xy = read_pixels(score_dir(seed, arm), proof, saved, geom)
        dist = np.linalg.norm((xy.astype(float) - target) / 128, axis=-1)
        changed = selected != ref["selected"]
        joints = list(csv_rows(score_dir(seed, arm) / "s16-m04-joints.csv"))[:17]
        rows[name] = {
            "mean_px": float(dist.mean()),
            "median_px": float(np.median(dist)),
            "p90_px": float(np.quantile(dist, 0.90)),
            "switch_pct": 100 * float(changed.mean()),
            "unchanged_px": float(dist[~changed].mean()),
            "changed_px": float(dist[changed].mean()),
            "joints": [
                {
                    "joint": j["joint"],
                    "PCK": float(j["PCK_all"]),
                    "unchanged_px": float(dist[~changed[:, i], i].mean()),
                    "mean_px": float(dist[:, i].mean()),
                    "switch_pct": 100 * float(changed[:, i].mean()),
                }
                for i, j in enumerate(joints)
            ],
        }
    return rows


def points(arm, weighted, shared):
    observations = []
    for s in SEEDS:
        name = "compact-" + label(s, arm)
        cache = (prev.SITE if arm in CONTROLS else OUT) / "draws"
        ids, truth, obs, digest = resample(name, weighted, cache_dir=cache)
        for k, v in (("ids", ids), ("truth", truth)):
            np.testing.assert_array_equal(shared.setdefault(k, v), v)
        proof = read(score_dir(s, arm) / "proof.json")
        if proof["matches"] != digest or proof["scores"]["AP"] != obs[0, 0]:
            raise ValueError("Replay mismatch for " + name)
        observations.append(obs)
    return np.stack(observations)


def compare(arm):
    validate()
    weighted = scoring()[1].weighted_ap
    from common import SIGMAS as official

    np.testing.assert_allclose(official, SIGMAS, atol=1e-10, rtol=0)
    shared = {}
    arms = list(CONTROLS) if arm == "controls" else [arm]
    out = {
        "plan": sha(OUT / "plan.json"),
        "seed": SEED,
        "draws": DRAWS,
        "pixels": {},
        "contrasts": {},
    }
    for a in arms:
        out["pixels"].update(inspect_scores(a))
    if arm != "controls":
        obs = points(arm, weighted, shared)
        for control in (*CONTROLS, *(["xy"] if arm != "xy" else [])):
            diff = obs - points(control, weighted, shared)
            mean = diff.mean(0)
            result = stats(mean)
            result["seeds"] = diff[:, 0, 0].tolist()
            result["sd"] = float(diff[:, 0, 0].std(ddof=1))
            if control == "vector":
                tail = 0.025 / len(ARMS)
                result["adjusted"] = np.quantile(mean[1:, 0], [tail, 1 - tail]).tolist()
            out["contrasts"][control] = result
            print(arm, control, result, flush=True)
    else:
        for a in arms:
            points(a, weighted, shared)
    write(OUT / "effects" / (arm + ".json"), out)


def report():
    methods = {**CONTROLS, **ARMS}
    data = list(rows())
    q = read(OUT / "queue.json") if (OUT / "queue.json").exists() else {}
    count = sum("AP" in r for r in data if r["method"] in ARMS)
    fitted = sum("epoch" in r for r in data if r["method"] in ARMS)
    lines = [
        "# MambaPose 同格座標 QAT",
        "",
        q.get("updated", "")
        + "　"
        + (q.get("note") or q.get("active") or "已建立清單"),
        "",
        "[佇列](STATUS.md) · [設計](../../../../docs/coordinates06.md) · [工作表](jobs.csv) · [數值](scores.csv) · [關節](joints.csv) · [訓練曲線](epochs.csv) · [版本](plan.json)",
        "",
        f"新訓練 {fitted} / 24，完整串接評分 {count} / 24。另有 6 組既有對照。空格代表仍待驗證。",
        "",
        "### 三個種子對照",
        "",
        "串接 Pose AP 使用精簡版 YOLO 的 10,750 個人框，與原版 70.941 同一評分流程。每組湊齊三個種子才列平均。差值為該方法減向量基準，同一套影像索引配對重抽 10,000 次，8 個主要比較各用 99.375% 區間。區間只反映固定模型下的影像變異。",
        "",
        "| 方法 | 平均 AP | AP 差 | 種子差標準差 | 校正區間 | 手腕 PCK | 同格平均偏移 px | 選格不同 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    detail, joints, curves, contrasts = [], [], [], []
    for arm, title in methods.items():
        path = OUT / "effects" / (("controls" if arm in CONTROLS else arm) + ".json")
        effects = read(path) if path.exists() else {}
        if effects and effects["plan"] != sha(OUT / "plan.json"):
            raise ValueError("Reused results from a different plan")
        group = [r for r in data if r["method"] == arm]
        for r in group:
            seed, name = r["seed"], r["id"]
            px = effects.get("pixels", {}).get(name, {})
            r.update({k: v for k, v in px.items() if k != "joints"})
            for j in px.get("joints", []):
                joints.append(
                    [
                        name,
                        seed,
                        arm,
                        *[
                            j[k]
                            for k in (
                                "joint",
                                "PCK",
                                "mean_px",
                                "unchanged_px",
                                "switch_pct",
                            )
                        ],
                    ]
                )
            train = (prev.training if arm in CONTROLS else training)(seed, arm)
            if train.exists():
                d = read(train)["diagnostics"]
                for e in d["epochs"]:
                    curves.append(
                        [
                            name,
                            seed,
                            arm,
                            e["epoch"],
                            e["objective"],
                            e["switch_fraction"],
                            e["epoch"] == d["retained"],
                        ]
                    )
            cells = [
                display(r.get(k))
                for k in (
                    "dev",
                    "confirmation",
                    "AP",
                    "AP75",
                    "wrists",
                    "mean_px",
                    "p90_px",
                )
            ]
            detail.append(
                f"| {seed} | {title} | {r.get('epoch', '—')} | "
                + " | ".join(cells)
                + " |"
            )

        def avg(k, group=group):
            return (
                display(np.mean([r[k] for r in group]))
                if all(k in r for r in group)
                else "—"
            )

        primary = effects.get("contrasts", {}).get("vector")
        gap = (
            f"{primary['AP']['difference']:+.3f} | {primary['sd']:.3f} | {interval(primary['adjusted'])}"
            if primary
            else "— | — | —"
        )
        lines.append(
            f"| {title} | {avg('AP')} | {gap} | {avg('wrists')} | {avg('mean_px')} | {avg('switch_pct')} |"
        )
        for k, delta in effects.get("contrasts", {}).items():
            contrasts.append(
                f"| {title} | {methods[k]} | "
                + " | ".join(f"{x:+.3f}" for x in delta["seeds"])
                + f" | {delta['AP']['difference']:+.3f} | {interval(delta['AP']['CI95'])} |"
            )
    lines.extend(
        [
            "",
            "### 每次訓練與整數推論",
            "",
            "開發和確認 AP 採用人工人框，與串接 AP 分開看。偏移以學生自己選的格子為準，比較兩個模型在該格的座標，單位為人體裁切像素。偏移變小仍需看人工標註的 AP 和 PCK。",
            "",
            "| 種子 | 方法 | 輪次 | 開發 | 確認 | 串接 AP | AP75 | 手腕 PCK | 平均偏移 | P90 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *detail,
            "",
            "### 各種子的配對差",
            "",
            "下表用左欄減右欄，95% 區間只作探索。是否優於向量基準以頁首校正區間判讀。",
            "",
            "| 方法 | 對照 | 1221 | 1222 | 1223 | 平均 AP 差 | 95% 區間 |",
            "|---|---|---:|---:|---:|---:|---:|",
            *contrasts,
        ]
    )
    fields = list(dict.fromkeys(k for r in data for k in r))
    write_csv(OUT / "scores.csv", fields, [[r.get(k) for k in fields] for r in data])
    write_csv(
        OUT / "joints.csv",
        ["id", "seed", "arm", "joint", "PCK", "mean_px", "unchanged_px", "switch_pct"],
        joints,
    )
    write_csv(
        OUT / "epochs.csv",
        ["id", "seed", "arm", "epoch", "vector_loss", "switch_fraction", "retained"],
        curves,
    )
    save_text(OUT / "RESULTS.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["report", "controls", *ARMS])
    action = p.parse_args().action
    if action != "report":
        compare(action)
    report()
