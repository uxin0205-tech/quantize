"""Exploratory equal-count sensitivity check for 3-bit changes in selected cells."""

from functools import partial

import numpy as np

from .protocol import read, sha, write
from .system_catalog import save_text, write_csv
from .system_eval import HERE, LABELS, official, scoring
from .system_stats import DRAWS, SEED
from .thesis_cells import DEST, digest
from .thesis_draws import verify, weights
from .thesis_replay import PAIRS, check, paired, replay, validated
from .thesis_tables import ci

ROOT = DEST / "matched"
RULES = {
    "joint_confidence": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "box_confidence": [0.5, 0.75],
    "area": [32**2, 96**2],
    "selection_seeds": [1213, 1214, 1215, 1216, 1217],
}


def strata(data):
    group = np.broadcast_to(np.arange(17), data["selected"].shape)
    for k, x in [
        ("joint_confidence", data["kp"][..., 2]),
        ("box_confidence", data["score"][:, None]),
        ("area", data["area"][:, None]),
    ]:
        bins = RULES[k]
        group = group * (1 + len(bins)) + np.digitize(x, bins)
    return group


def masks(group, changed, seed):
    # Randomize the order within each stratum. Take the same number on either side.
    rng = np.random.default_rng(seed)
    n = int(group.max()) + 1
    choices = [np.flatnonzero(changed), np.flatnonzero(~changed)]
    labels = group.ravel()
    counts = [np.bincount(labels[x], minlength=n) for x in choices]
    use = np.minimum(*counts)
    for ids, sizes in zip(choices, counts, strict=True):
        rng.shuffle(ids)
        ids = ids[np.argsort(labels[ids], kind="stable")]
        rank = np.arange(ids.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        take = ids[rank < use[labels[ids]]]
        np.testing.assert_array_equal(np.bincount(labels[take], minlength=n), use)
        mask = np.zeros(group.size, dtype=bool)
        mask[take] = True
        yield mask.reshape(group.shape)


def main():
    validated()
    a, b, pa, pb = paired(*PAIRS["qat3"])
    check(pa["inputs"] == sha(HERE / "crops/compact/proof.json"), "Crops changed")
    group = strata(a)
    changed = a["selected"] != b["selected"]
    write(
        ROOT / "rules.json",
        {
            **RULES,
            "before": pa["outputs"],
            "after": pb["outputs"],
            "draws": DRAWS,
            "seed": SEED,
            "strata": "joint index + pretreatment joint score, box score, area, left inclusive",
            "exploratory": True,
        },
    )
    images = sorted(x["id"] for x in read(LABELS)["images"])
    weighted = scoring()[1].weighted_ap
    base, info = verify(HERE / "scores/compact-parent", weighted, images)
    check(
        info["source_sha"] == pa["outputs"] and info["result"] == pa["scores"], "Parent"
    )
    samples = weights()
    draws = []
    rows = []
    for seed in RULES["selection_seeds"]:
        switch, stay = masks(group, changed, seed)
        check(not (switch & ~changed).any() and not (stay & changed).any(), seed)
        record = {"seed": seed, "each_n": int(switch.sum())}
        check(switch.sum() == stay.sum() and switch.any(), seed)
        pair = []
        for name, mask in [("switch", switch), ("stay", stay)]:
            kp = a["kp"].copy()
            kp[mask, :2] = b["kp"][mask, :2]
            source = digest(kp)
            job = f"{seed}-{name}"
            replay(
                ROOT,
                job,
                source,
                sha(LABELS),
                partial(official, d={**a, "kp": kp}, source=source),
            )
            d, rec = verify(ROOT / job, weighted, images)
            np.testing.assert_array_equal(d["gt"], base["gt"])
            v = np.r_[rec["result"]["AP"], [weighted(d, w) for w in samples]]
            pair.append(v)
            record.update(
                {
                    name + "_AP": v[0],
                    name + "_indices_sha": digest(mask),
                    name + "_mean_joint": float(a["kp"][..., 2][mask].mean()),
                    name + "_mean_box": float(a["score"][np.nonzero(mask)[0]].mean()),
                }
            )
        diff = pair[0] - pair[1]
        draws.append(diff)
        rows.append({**record, **ci(diff)})
    write_csv(ROOT / "effects.csv", list(rows[0]), [list(r.values()) for r in rows])
    overall = ci(np.mean(draws, axis=0))
    n = rows[0]["each_n"]
    write(
        ROOT / "summary.json",
        {
            "n": n,
            "total_changed": int(changed.sum()),
            "total_unchanged": int((~changed).sum()),
            "baseline": info["result"]["AP"],
            "mean_switch_minus_stay": overall,
            "mean_switch_AP": float(np.mean([x["switch_AP"] for x in rows])),
            "mean_stay_AP": float(np.mean([x["stay_AP"] for x in rows])),
        },
    )
    lines = [
        "# 3 位元訓練的等數量座標對照",
        "",
        f"固定 10,750 個人框與訓練前的關節信心。把 182,750 個關節輸出依部位、原關節信心、原人框信心及人框面積分層。每層取兩組中較少的數量，在各組內不放回抽樣。兩組每次各替換 {n:,} 個座標，涵蓋全部 {changed.sum():,} 個改選格輸出的 {100 * n / changed.sum():.2f}%。其餘座標都保持訓練前的值。",
        "",
        f"原本的 Pose AP 是 {info['result']['AP']:.3f}。每個抽樣種子各跑兩次完整 COCO 評分。差值取改選格組減同格組。",
        "",
        "| 配對種子 | 只換改選格組 | 只換同格組 | AP 差 |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['switch_AP']:.3f} | {r['stay_AP']:.3f} | {r['delta']:+.3f} |"
        )
    lines += [
        "",
        f"平均 AP 差為 **{overall['delta']:+.3f}**，逐圖配對的探索性 95% 區間為 [{overall['delta_lo']:+.3f}, {overall['delta_hi']:+.3f}]。每次重抽沿用同一組影像權重，先在五組配對上算差再平均，共 {DRAWS:,} 次。",
        "",
        "這是觀察全量結果後追加的敏感度分析。配對只平衡各層的數量，兩組可能仍有遮擋、可見度和動作難度差異。五個種子只改變抽到的關節，訓練仍只有一組。不同種子會重複用到相同的關節，區間只反映這五組配對下的影像抽樣波動。",
        "",
        "[分層切點](rules.json) · [每次測量](effects.csv) · [未配對的全量分析](../REPORT.md)",
    ]
    save_text(ROOT / "REPORT.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
