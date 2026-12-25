"""Additional, exploratory paired contrasts for the consolidated group 06 report."""

import numpy as np

from .ablation_analysis import resample
from .protocol import read, sha, write
from .site_plan import PREVIOUS, SITE, validate
from .system_eval import LABELS, scoring
from .thesis_draws import verify, weights

OUTPUT = SITE.parent / "summary"


def contrast(a, b):
    diff = a - b
    return {
        "difference": float(diff[0]),
        "CI95": np.quantile(diff[1:], [0.025, 0.975]).tolist(),
        "draws": len(diff) - 1,
    }


def main():
    validate()
    evaluate = scoring()[1].weighted_ap
    ids = sorted(d["id"] for d in read(LABELS)["images"])
    samples = weights()
    source = read(SITE / "diagnostics/coco.json")
    evidence = {"seed": 1213, "exploratory": True, "matches": {}, "contrasts": {}}
    truth = None
    for model in ("parent", "vector"):
        d = {}
        for arm in ("regression", "site"):
            directory = SITE / "diagnostics/coco" / (model + "-" + arm)
            packed, info = verify(directory, evaluate, ids)
            if info["result"] != source["models"][model]["scores"][arm]:
                raise ValueError(model)
            if truth is None:
                truth = packed["gt"]
            np.testing.assert_array_equal(truth, packed["gt"])
            d[arm] = np.r_[info["result"]["AP"], [evaluate(packed, w) for w in samples]]
            evidence["matches"][model + "-" + arm] = info["matches_sha"]
        evidence["contrasts"][model] = contrast(d["regression"], d["site"])
    for phase in ("Y", "M"):
        ablation = read(PREVIOUS / (phase + ".json"))
        if ablation["plan"] != sha(PREVIOUS / "plan.json"):
            raise ValueError("Changed ablation plan")
        values = {}
        for method in ("T4", "J4"):
            p = ablation["profiles"][method]
            image_ids, gt, obs, digest = resample(p["name"], evaluate)
            np.testing.assert_array_equal(ids, image_ids)
            np.testing.assert_array_equal(truth, gt)
            if digest != p["match"] or obs[0, 0] != p["AP"]:
                raise ValueError(p["name"])
            values[method] = obs[:, 0]
            evidence["matches"][p["name"]] = digest
        evidence["contrasts"][phase] = contrast(values["T4"], values["J4"])
    write(OUTPUT / "paired.json", evidence)
    print(evidence["contrasts"])


if __name__ == "__main__":
    main()
