"""Separate official post-NMS AP into five loose and five strict thresholds."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from final06.protocol import read, sha, write
from final06.system_eval import BASE, HERE, scoring
from final06.system_stats import pack

from .estimate import DRAWS, ROOT, SEED, SEEDS, cache_dir, resample, trials
from .figures import M_NAMES, Y_NAMES
from .resampling import draws
from .share import DATA, SHARE, M, Y, save_table
from .thresholds import LEVELS, parent

BASE_DIR = ROOT / "official-oks"
PLAN = Path(__file__).with_name("BANDS.md")
METRICS = ("loose", "strict", "strict_minus_loose")


def score_one(tag, weighted, common):
    match, _, point, digest = pack(tag, weighted)
    for k in ("gt", "image_ids"):
        np.testing.assert_array_equal(common.setdefault(k, match[k]), match[k])
    if match["tp"].shape != match["fp"].shape or match["tp"].shape[0] != 10:
        raise ValueError("Ten matching thresholds required")

    def window(lo, hi):
        return {**match, "tp": match["tp"][lo:hi], "fp": match["fp"][lo:hi]}

    parts = [weighted(window(i, i + 1)) for i in range(10)]
    r = read(HERE / "scores" / tag / (BASE + "-scores.json"))["result"]
    np.testing.assert_allclose(
        [parts[0], parts[5], np.mean(parts), point[0]],
        [r["AP50"], r["AP75"], r["AP"], r["AP"]],
        rtol=0,
        atol=1e-7,
    )
    row = {
        "id": tag,
        "matches": digest,
        **{f"AP{k}": float(v) for k, v in zip(LEVELS, parts, strict=True)},
        "loose": float(np.mean(parts[:5])),
        "strict": float(np.mean(parts[5:])),
        "AP": r["AP"],
    }
    return row, window(0, 5), window(5, 10)


def sample(row, a, b, weighted):
    tag = row["id"]
    src = cache_dir(tag)
    _, _, full, digest = resample(tag, weighted, cache_dir=src)
    if digest != row["matches"]:
        raise ValueError("Input changed")
    cache = BASE_DIR / (tag + ".npy")
    receipt = cache.with_suffix(".json")
    key = {
        "plan": sha(PLAN),
        "matches": digest,
        "draws": DRAWS,
        "seed": SEED,
        "original": sha(src / f"{tag}-{digest}-{SEED}-{DRAWS}.npy"),
    }
    if not receipt.exists():
        x = np.array([[weighted(a, w), weighted(b, w)] for w in draws(5000)])
        np.testing.assert_allclose(x.mean(1), full[1:, 0], rtol=0, atol=1e-9)
        with NamedTemporaryFile(dir=BASE_DIR, delete=False) as f:
            np.save(f, x)
        os.replace(f.name, cache)
        write(receipt, {**key, "sample": sha(cache)})
    if read(receipt) != {**key, "sample": sha(cache)}:
        raise ValueError("Changed per-threshold bootstrap")
    x = np.load(cache, allow_pickle=False)
    if x.shape != (DRAWS, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid values")
    one = next(draws(5000))
    np.testing.assert_allclose(
        x[0], [weighted(a, one), weighted(b, one)], rtol=0, atol=1e-9
    )
    values = np.vstack(([row["loose"], row["strict"]], x))
    np.testing.assert_allclose(values.mean(1), full[:, 0], rtol=0, atol=1e-9)
    return values


def examine(area, partial):
    where = Y if area == "yolo" else M
    methods = Y_NAMES if area == "yolo" else M_NAMES
    need = {parent(area, k) for k in methods}
    weighted = scoring()[1].weighted_ap
    shared = {}
    values = {}
    hashes = {}
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    for arm, s, det, pose in trials(area):
        if s is None and arm not in need:
            continue
        tag = f"{det}-{pose}"
        if partial and not (HERE / "scores" / tag / "proof.json").is_file():
            continue
        row, a, b = score_one(tag, weighted, shared)
        values[arm, s] = sample(row, a, b, weighted)
        hashes[tag] = sha(BASE_DIR / (tag + ".json"))
        print("Verified paired draws", tag, flush=True)
    if partial:
        return
    main = read(ROOT / (area + ".json"))
    data = []
    saved = {}
    for arm, name in methods.items():
        ref = parent(area, arm)
        diff = np.stack([values[arm, s] - values[ref, None] for s in SEEDS])
        comparison = main["effects"][arm + "-" + ref]
        np.testing.assert_allclose(
            diff[:, 0].mean(1), comparison["seeds"], rtol=0, atol=1e-7
        )
        by_seed = np.concatenate([diff, diff[:, :, [1]] - diff[:, :, [0]]], axis=-1)
        for i, metric in enumerate(METRICS):
            y = by_seed[:, :, i]
            avg = y.mean(0)
            lo, hi = np.quantile(avg[1:], [0.025, 0.975])
            data.append(
                {
                    "arm": arm,
                    "method": name,
                    "baseline": ref,
                    "metric": metric,
                    **{str(s): float(v) for s, v in zip(SEEDS, y[:, 0], strict=True)},
                    "difference": float(avg[0]),
                    "low95": float(lo),
                    "high95": float(hi),
                }
            )
            saved[arm + "." + metric] = avg
    delta = np.array(list(saved.values()))
    largest = np.abs(delta[:, 1:] - delta[:, [0]]).max(0)
    width = float(np.quantile(largest, 0.95))
    for row in data:
        row.update(
            sim_low=row["difference"] - width, sim_high=row["difference"] + width
        )
    dest = SHARE / where / "data/oks-bands.csv"
    audit = ROOT / (area + "-oks-draws.csv")
    save_table(dest, data)
    save_table(
        audit,
        [
            {"draw": k, **{key: float(a[k]) for key, a in saved.items()}}
            for k in range(DRAWS + 1)
        ],
    )
    write(
        dest.with_suffix(".json"),
        {
            "code": sha(Path(__file__)),
            "plan": sha(PLAN),
            "scores": sha(ROOT / (area + ".json")),
            "summary": sha(dest),
            "audit": sha(audit),
            "verified": hashes,
            "group_size": len(data),
            "simultaneous_half_width": width,
            "seed": SEED,
            "draws": DRAWS,
        },
    )
    print("Maximum-error band", area, len(data), width, flush=True)


def full():
    from .explore import table

    ref = table(DATA / "systems.csv")
    if len({r["id"] for r in ref}) != 181 or len(ref) != 181:
        raise ValueError("Missing COCO records")
    weighted = scoring()[1].weighted_ap
    rows = []
    common = {}
    for system in ref:
        row, _, _ = score_one(system["id"], weighted, common)
        np.testing.assert_allclose(row["AP"], float(system["AP"]), rtol=0, atol=1e-7)
        rows.append(row)
    save_table(DATA / "oks-ap.csv", rows)
    print("Recomputed", len(rows), "sets of ten COCO thresholds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area", choices=("yolo", "mamba", "full"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    if args.area == "full":
        full()
    else:
        examine(args.area, args.partial)
