"""Replay the official metrics and aggregate paired, fixed-model image resamples on CPU."""

import json
import os

import numpy as np

from .ablation_analysis import DRAWS, SEED, motion, resample, stats
from .protocol import ROOT, read, sha
from .results_summary import build, check
from .site_plan import ARMS, PREVIOUS, SEEDS, SITE
from .site_results import differences
from .system_eval import HERE, scoring
from .system_stats import pack

DEST = ROOT / "results"
FOLDER = ("01-YOLO", "02-MambaPose", "03-System", "04-Innovation")


def models(runs):
    """Bind each QMS to its evaluation by content, including alternate LUT runtimes."""
    files = {}
    for directory in (ROOT / "release_final06", HERE.parent):
        for path in sorted(directory.rglob("*.qms")):
            files.setdefault(sha(path), []).append(path)
    index = {}
    for n, r in runs.items():
        if n == "reference":
            continue
        for label, key, folder in [
            ("YOLO", "s16", HERE / "detections" / r["s16"]),
            ("M04", "m04", HERE / "scores" / n),
        ]:
            name = r[key]
            p = read(folder / "proof.json")
            digest = p["qms"]
            candidates = files[digest]
            path = next((f for f in candidates if f.stem == name), candidates[0])
            check(path.stat().st_size == p["bytes"] and p["with_fp_opcode"] == 0, name)
            item = [
                label,
                name,
                r["row"]["S16 位元" if key == "s16" else "M04 位元"],
                r["row"]["S16 配置" if key == "s16" else "M04 配置"],
                p["bytes"],
                str(path.relative_to(ROOT)),
                digest,
                p["with_fp_opcode"],
            ]
            check(index.setdefault((label, name), item) == item, n)
    return list(index.values())


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    data = build()
    final = data["final"]
    check(
        data["total"] == 68
        and data["completed"] == 15
        and final
        and final["seed"] == SEED
        and final["draws"] == DRAWS,
        "incomplete",
    )
    out = {
        "system": sha(HERE / "sources.json"),
        "study": sha(SITE / "effects.json"),
        "models": models(data["runs"]),
        "verification": {},
    }
    ap = scoring()[1].weighted_ap
    for n, r in data["runs"].items():
        packed, _, points, digest = pack(n, ap)
        if n == "reference":
            ids, gt = packed["image_ids"], packed["gt"]
        np.testing.assert_array_equal(ids, packed["image_ids"])
        np.testing.assert_array_equal(gt, packed["gt"])
        check(digest == r["match"] and r["AP"] == points[0], n)
        out["verification"][n] = digest
    print(
        "COCO replayed", len(data["runs"]), "model IDs", len(out["models"]), flush=True
    )

    def get(name, folder):
        images, truth, obs, digest = resample(name, ap, cache_dir=folder / "draws")
        np.testing.assert_array_equal(ids, images)
        np.testing.assert_array_equal(gt, truth)
        check(digest == out["verification"][name], name)
        return obs

    parent = get("compact-parent", PREVIOUS)
    points = {}
    for v in final["models"]:
        n = "compact-" + v["id"]
        obs = get(n, SITE)
        for k, val in motion(HERE / "scores" / n).items():
            check(v[k] == val, n, k)
        np.testing.assert_allclose(obs[0], [v["AP"], v["F1"]], atol=1e-10, rtol=0)
        points[v["seed"], v["method"]] = obs
    np.testing.assert_array_equal(
        points[1221, "vector"], get("compact-vector", PREVIOUS)
    )
    check(differences(points) == final["effects"], "primary paired contrasts")
    check(
        final["advance"]
        == all(
            final["effects"][k]["AP"]["CI98.75"][0] > 0 for k in ("vector", "spatial")
        ),
        "threshold",
    )
    out.update(
        seed=SEED,
        draws=DRAWS,
        exploratory={},
        baseline_motion=motion(HERE / "scores/compact-parent"),
    )
    for k in ARMS:
        delta = np.stack([points[s, k] - parent for s in SEEDS])
        result = stats(delta.mean(axis=0))
        result["seed_AP_deltas"] = delta[:, 0, 0].tolist()
        out["exploratory"][k] = result
        print(k, result["AP"])
    DEST.mkdir(exist_ok=True)
    (DEST / "audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
