"""Use the BBAT source-group bootstrap paired by model, view and image order."""

import numpy as np
from assemble import DEST, putcsv
from bbat import ORDER, RECEIPTS
from study import BASE, PLAN, read, sha

SEED, DRAWS, GROUPS = 1229, 2000, 232


def distribution(r):
    # These arrays are produced by yolo_bbathead/z1fp/code/paired_z.py.
    root = BASE / "z1fp"
    stem = r["run"] + "-dev"
    path = root / "measurements" / (stem + ".json")
    d = read(path)
    assert (
        d["key"] == r["key"] and d["view"] == "dev" and d["data"]["bbat_ids"] == ORDER
    )
    scores = read(RECEIPTS / (r["key"] + ".json"))["metrics"]
    with np.load(root / "resample" / (stem + ".npz"), allow_pickle=False) as z:
        assert z["seed"] == SEED and z["groups"] == GROUPS
        assert z["order"] == ORDER and z["record"] == sha(path)
        assert z["draws"].shape == (DRAWS, 5)
        values = np.array([scores["ball_AP"], scores["bat_AP"]])
        np.testing.assert_allclose(z["point"][:2], values, rtol=0, atol=1e-7)
        return values, z["draws"][:, :2]


def paired():
    series = read(PLAN)["series"]["z1fp"]
    result = []
    for a, b in zip(series[::2], series[1::2], strict=True):
        assert a["bits"] == b["bits"] and b["method"] == a["method"] + " + Z1FP"
        ref, before = distribution(a)
        updated, after = distribution(b)
        for i, metric in enumerate(("ball_AP", "bat_AP")):
            low, high = np.percentile(after[:, i] - before[:, i], [2.5, 97.5])
            result.append(
                dict(
                    parent=a["method"] + str(a["bits"]),
                    metric=metric,
                    base_AP=float(ref[i]),
                    Z1FP_AP=float(updated[i]),
                    delta_AP=float(updated[i] - ref[i]),
                    low_95=float(low),
                    high_95=float(high),
                    images=600,
                    groups=GROUPS,
                    draws=DRAWS,
                    seed=SEED,
                )
            )
    putcsv(DEST / "z1fp_intervals.csv", result)
    return result


if __name__ == "__main__":
    paired()
