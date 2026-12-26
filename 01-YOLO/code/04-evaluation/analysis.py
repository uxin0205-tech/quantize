"""Predefined paired S16 comparisons. Evaluations use the original Joint4 evaluator."""

import numpy as np

from final06.ablation_analysis import resample
from final06.protocol import read, sha, write
from final06.system_catalog import save_text, write_csv
from final06.system_eval import BASE, HERE, LABELS, boxes_for, scoring
from final06.thesis_replay import replay

from .yolo import ARMS, ROOT, SEEDS, name


def person(det, evaluator):
    folder = HERE / "detections" / det
    pred = boxes_for(det)
    evidence = read(folder / "proof.json")
    if (
        evidence["with_fp_opcode"]
        or evidence["batch"] != 1
        or evidence["threshold"] != 0.25
    ):
        raise ValueError("Wrong S16 evaluation")
    if (
        det != "compact"
        and evidence["qms"] != read(ROOT / "models" / det / "model.json")["qms"]
    ):
        raise ValueError("Unmatched S16 export")
    digest = sha(folder / "boxes.json")

    def run(out):
        evaluator.OUT = out
        evaluator.evaluate(pred, BASE, False, 0.25, len(pred), digest)

    return replay(
        ROOT / "person",
        det,
        digest,
        sha(LABELS.with_name("instances_val2017.json")),
        run,
    )


def main():
    evaluator = scoring()[1]
    control = read(HERE / "scores/compact-w6467/proof.json")
    data = {}
    rows = []
    common = None
    for det in ["compact", *[name(s, a) for s in SEEDS for a in ARMS]]:
        label = det + "-w6467"
        folder = HERE / "scores" / label
        proof = read(folder / "proof.json")
        if (
            proof["s16"] != det
            or proof["inputs"] != sha(HERE / "crops" / det / "proof.json")
            or proof["outputs"] != sha(folder / "outputs.npz")
            or any(
                proof[k] != control[k]
                for k in (
                    "qms",
                    "m04",
                    "manifest",
                    "source",
                    "with_fp_opcode",
                    "batch",
                    "joint_group",
                )
            )
        ):
            raise ValueError("Changed common pose settings")
        p = person(det, evaluator)
        q = proof["scores"]
        ids, gt, values, _ = resample(
            label, evaluator.weighted_ap, cache_dir=ROOT / "draws"
        )
        if common is None:
            common = (ids, gt)
        for test, expect in zip((ids, gt), common, strict=True):
            np.testing.assert_array_equal(test, expect)
        data[det] = values
        rows.append(
            [
                det,
                p["AP"],
                q["boxes"],
                *[
                    q[k]
                    for k in (
                        "AP",
                        "AP75",
                        "AP_M",
                        "AP_L",
                        "F1",
                        "wrists",
                        "arms",
                        "FP",
                        "FN",
                    )
                ],
            ]
        )
    write_csv(
        ROOT / "scores.csv",
        [
            "detector",
            "person_AP",
            "boxes",
            "pose_AP",
            "AP75",
            "AP_M",
            "AP_L",
            "F1",
            "wrists",
            "arms",
            "FP",
            "FN",
        ],
        rows,
    )
    from .geometry import diagnostic

    diagnostic(list(data))
    effects = {}
    lines = [
        "# YOLO 人框投影的配對比較",
        "",
        "固定 M04 W6467。三種子平均，10,000 次配對影像重抽。兩個主比較各用 97.5% 區間。",
        "",
        "| 比較 | 各種子差值 | 平均 Δ Pose AP | 區間 |",
        "|---|---|---:|---|",
    ]
    for ref in ("equal", "shuffle", "compact"):
        delta = np.stack(
            [
                data[name(s, "crop")]
                - data["compact" if ref == "compact" else name(s, ref)]
                for s in SEEDS
            ]
        )
        paired = delta.mean(0)[:, 0]
        tail = 0.025 if ref == "compact" else 0.0125
        lo, hi = np.quantile(paired[1:], [tail, 1 - tail])
        effects[ref] = {
            "per_seed": delta[:, 0, 0].tolist(),
            "delta": float(paired[0]),
            "ci": [float(lo), float(hi)],
            "coverage": 1 - 2 * tail,
            "primary": ref != "compact",
        }
        seed_text = " / ".join(f"{v:+.3f}" for v in delta[:, 0, 0])
        lines.append(
            f"| crop − {ref} | {seed_text} | {paired[0]:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
        )
    lines.extend(
        [
            "",
            "compact 為未調整的精簡版，僅列探索性 95% 區間。區間不含重新訓練的不確定性。逐組見 [scores.csv](scores.csv)。",
            "",
        ]
    )
    save_text(ROOT / "RESULTS.md", "\n".join(lines))
    write(ROOT / "effects.json", effects)


if __name__ == "__main__":
    main()
