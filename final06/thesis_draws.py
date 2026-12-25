"""Reproduce matched image bootstraps for new detector and score-swap measurements."""

import numpy as np

from .protocol import read, sha, write
from .system_eval import BASE, HERE, LABELS, scoring
from .system_stats import DRAWS, SEED
from .thesis_replay import BOX, DETECTORS, OUT, PAIRS, SWAP, check, validated

CACHE = OUT / "draws"


def weights():
    gen = np.random.default_rng(SEED)
    return np.stack(
        [np.bincount(gen.integers(0, 5000, 5000), minlength=5000) for _ in range(DRAWS)]
    )


def verify(folder, weighted, images):
    rec = read(folder / (BASE + "-scores.json"))
    path = folder / (BASE + "-matches.npz")
    check(sha(path) == rec["matches_sha"], path)
    with np.load(path, allow_pickle=False) as archive:
        p = dict(archive)
    np.testing.assert_array_equal(p["image_ids"], images)
    check(p["gt"].shape == (5000,) and rec["result"]["images"] == 5000, path)
    keep = np.any(p["tp"] | p["fp"], axis=0)
    for k in ("tp", "fp", "groups", "scores"):
        p[k] = p[k][..., keep]
    check(abs(weighted(p) - rec["result"]["AP"]) < 1e-7, "AP replay mismatch", folder)
    return p, rec


def main():
    data = validated()
    weighted = scoring()[1].weighted_ap
    images = sorted(x["id"] for x in read(LABELS)["images"])
    samples = weights()
    jobs = [BOX / name for name in DETECTORS]
    for a, b in PAIRS.values():
        jobs.extend([SWAP / f"xy-{a}_score-{b}", SWAP / f"xy-{b}_score-{a}"])
    CACHE.mkdir(exist_ok=True, parents=True)
    refs = {}
    record = {}
    for folder in jobs:
        table, info = verify(folder, weighted, images)
        ns = folder.parent.name
        np.testing.assert_array_equal(table["gt"], refs.setdefault(ns, table["gt"]))
        digest = info["matches_sha"]
        path = CACHE / f"{folder.name}-{digest}-{SEED}-{DRAWS}.npy"
        if not path.is_file():
            result = np.array([weighted(table, w) for w in samples])
            with path.open("xb") as f:
                np.save(f, result)
        draws = np.load(path, allow_pickle=False)
        check(draws.shape == (DRAWS,) and np.isfinite(draws).all(), path)
        check(abs(weighted(table, samples[0]) - draws[0]) < 1e-7, path)
        record[folder.name] = {
            "file": path.name,
            "sha": sha(path),
            "match": digest,
            "AP": info["result"]["AP"],
        }
        print(folder.name, round(info["result"]["AP"], 4), flush=True)

    # Reuse the original 06 pose draws. Verify the first draw with the same sampled image IDs.
    parents = {"reference", *(k + "-w6467" for k in DETECTORS)}
    parents.update(
        k
        for k in data["runs"]
        if k.startswith("compact-")
        or k
        in ("w8-w8", "yfour-mchoice", "ygate-mstart", "ygate-mvector", "ygate-mspatial")
    )
    previous = {}
    for name in sorted(parents):
        folder = HERE / "scores" / name
        p, info = verify(folder, weighted, images)
        np.testing.assert_array_equal(p["gt"], refs[SWAP.name])
        digest = info["matches_sha"]
        path = HERE / "resampling" / f"{name}-{digest}-{SEED}-{DRAWS}.npy"
        draws = np.load(path, allow_pickle=False)
        check(
            info["result"]["AP"] == data["runs"][name]["AP"]
            and digest == data["runs"][name]["match_sha"],
            name,
        )
        check(
            draws.shape == (DRAWS, 2)
            and abs(weighted(p, samples[0]) - draws[0, 0]) < 1e-7,
            path,
        )
        previous[name] = {
            "file": path.name,
            "sha": sha(path),
            "match": digest,
            "AP": info["result"]["AP"],
        }
    write(
        OUT / "evidence.json",
        {
            "seed": SEED,
            "draws": DRAWS,
            "images": len(images),
            "gt": {k: int(v.sum()) for k, v in refs.items()},
            "source": sha(HERE / "sources.json"),
            "new": record,
            "prior": previous,
        },
    )


if __name__ == "__main__":
    main()
