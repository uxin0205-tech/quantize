"""Analyze changed and unchanged joint selections by replaying the official 06 scorer."""

import hashlib
from functools import partial

import numpy as np

from .protocol import read, sha, write
from .system_catalog import save_text, write_csv
from .system_eval import BASE, HERE, LABELS, official, scoring
from .system_stats import DRAWS, SEED
from .thesis_draws import CACHE, verify, weights
from .thesis_replay import OUT, PAIRS, SWAP, check, load_pose, paired, replay, validated
from .thesis_tables import ci, points

DEST = OUT / "cell_change"
LABEL = {
    "uniform_to_table": "W4 → T4",
    "scale_to_table": "本地 LSQ4 → T4",
    "qat3": "3 位元訓練前 → 後",
    "qat4": "4 位元訓練前 → 後",
}


def digest(kp):
    return hashlib.sha256(kp.tobytes()).hexdigest()


def hybrids():
    ref, pr = load_pose("w8")
    crop = sha(HERE / "crops/compact/proof.json")
    annotation = sha(LABELS)
    counts = {}
    for key, (a, b) in PAIRS.items():
        l, r, pl, p = paired(a, b)
        check(crop == pl["inputs"] == pr["inputs"], key)
        for field in ("ids", "bbox", "area", "score"):
            np.testing.assert_array_equal(l[field], ref[field])
        before, after = l["selected"], r["selected"]
        changed = before != after
        same_a, same_b = (x == ref["selected"] for x in (before, after))
        counts[key] = {
            "total": changed.size,
            "changed": int(changed.sum()),
            "to_W8": int((~same_a & same_b).sum()),
            "from_W8": int((same_a & ~same_b).sum()),
            "changed_other": int((changed & ~same_a & ~same_b).sum()),
            "percent": 100 * float(changed.mean()),
        }
        full = l["kp"].copy()
        full[..., :2] = r["kp"][..., :2]
        xy = SWAP / f"xy-{b}_score-{a}"
        check(digest(full) == read(xy / (BASE + "-scores.json"))["source_sha"], xy)
        combined = l["kp"].copy()
        for arm, mask in (("switch", changed), ("stay", ~changed)):
            name = key + "-" + arm
            kp = l["kp"].copy()
            kp[mask, :2] = r["kp"][mask, :2]
            combined[mask] = kp[mask]
            np.testing.assert_array_equal(kp[..., 2], l["kp"][..., 2])
            source = digest(kp)
            replay(
                DEST,
                name,
                source,
                annotation,
                partial(official, d={**l, "kp": kp}, source=source),
            )
            write(
                DEST / name / "origin.json",
                {
                    "before": pl["outputs"],
                    "after": p["outputs"],
                    "w8": pr["outputs"],
                    "confidence": a,
                    "crop_sha": crop,
                    "kp_sha": source,
                    "mask": arm,
                    "replaced": int(mask.sum()),
                    "diagnostic": True,
                },
            )
        np.testing.assert_array_equal(combined, full)
    return counts


def summarize(counts):
    evidence = read(OUT / "evidence.json")
    check(
        evidence["source"] == sha(HERE / "sources.json")
        and (evidence["seed"], evidence["draws"]) == (SEED, DRAWS),
        "Bootstrap protocol",
    )
    images = sorted(x["id"] for x in read(LABELS)["images"])
    weighted = scoring()[1].weighted_ap
    samples = weights()
    entries = []
    with np.load(HERE / "scores/compact-w8" / (BASE + "-matches.npz")) as data:
        truth = data["gt"]
    check(int(truth.sum()) == 6352, "Unexpected ground truth")

    def draws(folder, origin=None):
        table, info = verify(folder, weighted, images)
        np.testing.assert_array_equal(table["gt"], truth)
        if origin:
            record = evidence[origin][folder.name]
            check(
                info["matches_sha"] == record["match"]
                and info["result"]["AP"] == record["AP"],
                folder,
            )
            prior = origin == "prior"
            values = points(
                {folder.name: record},
                HERE / "resampling" if prior else CACHE,
                prior,
            )[folder.name]
            check(abs(values[1] - weighted(table, samples[0])) < 1e-7, folder)
            return values
        return np.r_[info["result"]["AP"], [weighted(table, w) for w in samples]]

    for key, (a, b) in PAIRS.items():
        baseline = HERE / "scores" / ("compact-" + a)
        start = draws(baseline, "prior")
        both = draws(SWAP / f"xy-{b}_score-{a}", "new")
        switch = draws(DEST / (key + "-switch"))
        stay = draws(DEST / (key + "-stay"))
        gain_switch = ((switch - start) + (both - stay)) / 2
        gain_stay = ((stay - start) + (both - switch)) / 2
        np.testing.assert_allclose(
            gain_switch + gain_stay, both - start, atol=1e-9, rtol=0
        )
        entries.append(
            {
                "setting": key,
                **counts[key],
                "original_AP": start[0],
                "only_switch_AP": switch[0],
                "only_stay_AP": stay[0],
                "all_xy_AP": both[0],
                **ci(both - start, "total_xy"),
                **ci(gain_switch, "switch"),
                **ci(gain_stay, "stay"),
                **ci(switch - stay, "difference"),
                **ci(both - switch - stay + start, "interaction"),
            }
        )
        print(key, "AP change", gain_switch[0], gain_stay[0], flush=True)
    write_csv(
        DEST / "effects.csv", list(entries[0]), [list(row.values()) for row in entries]
    )
    return entries


def report(rows):
    lines = [
        "# MambaPose 改選位置格與座標改善",
        "",
        "固定精簡版 YOLO 的 10,750 個人框、17 個關節和 A 的信心。每個關節從 48 個位置格選一格，再預測座標。依 A、B 是否選同一格分組，分別只將其中一組的座標換成 B。四種輸出都用原版 B1 的排序、OKS 去重與 5,000 張 COCO 影像重新評分。",
        "",
        "| A → B | 換格比例 | A 的 AP | 只換改選格的座標 | 只換同格的座標 | 全換座標 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        v = [
            r[k] for k in ("original_AP", "only_switch_AP", "only_stay_AP", "all_xy_AP")
        ]
        lines.append(
            f"| {LABEL[r['setting']]} | {r['percent']:.2f}% | "
            + " | ".join(f"{x:.3f}" for x in v)
            + " |"
        )
    lines += [
        "",
        "### 兩組座標分別帶來多少 AP 差異",
        "",
        "AP 會受到排序和去重影響。先換改選格組再換同格組，接著以反方向計算。每組取兩種順序的平均 AP 增量，兩欄相加等於全換座標的總增量。差距欄是改選格組減同格組。",
        "",
        "| A → B | 改選格組 | 同格組 | 差距 |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        effects = [
            f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"
            for k in ("switch", "stay", "difference")
        ]
        lines.append(f"| {LABEL[r['setting']]} | " + " | ".join(effects) + " |")
    lines += [
        "",
        f"括號為逐圖配對重抽 {DRAWS:,} 次的探索性 95% 區間，種子 {SEED}。比例的分母為每組 182,750 個關節輸出，包含未配對成功的人框。這項分析用預測結果分組，未強制改寫模型內部選格。無法單獨證明選格造成改善。W8 僅供檢查選格一致程度。混合輸出只用於診斷。",
        "",
        "[精確數值與 W8 選格變化](effects.csv) · [原始的信心對照](../swap.csv) · [分析程式](../../../../final06/thesis_cells.py)",
    ]
    save_text(DEST / "REPORT.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    validated()
    report(summarize(hybrids()))
