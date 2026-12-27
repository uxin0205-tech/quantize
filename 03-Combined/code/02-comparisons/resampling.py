"""Replay saved detector or external AP, reweighting images in the fixed label order."""

import os
from tempfile import NamedTemporaryFile

import numpy as np

from final06.protocol import read, sha, write
from final06.system_eval import BASE

from .estimate import DRAWS, ROOT, SEED


def draws(n):
    if (SEED, DRAWS) != (1213, 10000):
        raise ValueError("Unregistered resampling scheme")
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS):
        yield np.bincount(rng.integers(0, n, n), minlength=n)


def verified(directory, source, annotation, weighted):
    receipt = read(directory / (BASE + "-scores.json"))
    f = directory / (BASE + "-matches.npz")
    if (
        receipt["source_sha"] != source
        or receipt["annotations_sha"] != sha(annotation)
        or sha(f) != receipt["matches_sha"]
    ):
        raise ValueError(("Score source differs", directory))
    scores = receipt["result"]
    with np.load(f, allow_pickle=False) as file:
        a = dict(file)
    n = len(a["image_ids"])
    if (
        n != scores["images"]
        or np.any(np.diff(a["image_ids"]) <= 0)
        or len(a["gt"]) != n
        or np.any(a["gt"] < 0)
        or not np.isfinite(a["scores"]).all()
        or np.any(np.diff(a["scores"]) > 0)
        or not np.all((a["groups"] >= 0) & (a["groups"] < n))
        or a["tp"].shape != a["fp"].shape
        or a["tp"].shape != (10, len(a["scores"]))
    ):
        raise ValueError("Incorrect or misordered image matches")
    keep = np.any(a["tp"] | a["fp"], axis=0)
    for k in ("tp", "fp", "groups", "scores"):
        a[k] = a[k][..., keep]
    np.testing.assert_allclose(weighted(a), scores["AP"], rtol=0, atol=1e-7)
    return a, scores, receipt["matches_sha"]


def sampled(name, a, digest, weighted):
    folder = ROOT / "auxiliary"
    folder.mkdir(exist_ok=True, parents=True)
    scheme = f"{name}-{digest}-{SEED}-{DRAWS}"
    cache = folder / (scheme + ".npy")
    record = folder / (scheme + ".json")
    n = len(a["image_ids"])
    if not (record.is_file() and cache.is_file()):
        values = np.fromiter(
            (weighted(a, w) for w in draws(n)), count=DRAWS, dtype=float
        )
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            np.save(f, values, allow_pickle=False)
        os.replace(f.name, cache)
        write(record, {"draws_sha": sha(cache), "matches": digest, "images": n})
    proof = read(record)
    if proof != {"draws_sha": sha(cache), "matches": digest, "images": n}:
        raise ValueError("Damaged resampling file")
    values = np.load(cache, allow_pickle=False)
    if values.shape != (DRAWS,) or not np.isfinite(values).all():
        raise ValueError("Incomplete AP draws")
    np.testing.assert_allclose(
        values[0], weighted(a, next(draws(n))), atol=1e-9, rtol=0
    )
    return np.r_[weighted(a), values]
