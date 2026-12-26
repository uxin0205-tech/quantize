"""Post hoc CPU-only decomposition. Never write diagnostic outputs into official score folders."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from final06.coordinate_results import read_pixels
from final06.protocol import read, sha, write
from final06.system_catalog import write_csv
from final06.system_eval import HERE, boxes_for, lock, official
from research06.yolo import ROOT, SEEDS, name


def load(det):
    path = HERE / "scores" / (det + "-w6467")
    p = read(path / "proof.json")
    geo = HERE / "crops" / det
    crop = read(geo / "proof.json")
    if not (
        p["s16"] == det
        and p["m04"] == "w6467"
        and p["inputs"] == sha(geo / "proof.json")
        and p["source"] == sha(HERE / "sources.json")
        and p["outputs"] == sha(path / "outputs.npz")
        and p["scores"]["images"] == 5000
        and p["with_fp_opcode"] == 0
        and p["scores"]["boxes"] == crop["n"] == 10750
        and crop["geometry"] == sha(geo / "geometry.npz")
    ):
        raise ValueError(det)
    with np.load(geo / "geometry.npz", allow_pickle=False) as f:
        g = dict(f)
    with np.load(path / "outputs.npz", allow_pickle=False) as f:
        data = dict(f)
    for k in ("ids", "bbox", "area", "score"):
        np.testing.assert_array_equal(data[k], g[k])
    xy = read_pixels(path, p, data, g).astype(np.float32) / 128
    keys = [(b["image_id"], b["score"]) for b in boxes_for(det)]
    np.testing.assert_array_equal([v[0] for v in keys], g["ids"])
    return p, g, xy, data, keys


def intervention(reference, tested, mask, change_frame, change_network):
    p, geo, xy, data, _ = reference
    candidate, new_geo, new_xy, new_data, _ = tested
    if change_frame:
        geo = {k: v.copy() for k, v in geo.items()}
        for k, v in geo.items():
            v[mask] = new_geo[k][mask]
    keypoints = data["kp"].copy()
    if change_network:
        xy = xy.copy()
        xy[mask] = new_xy[mask]
        keypoints[mask, :, 2] = new_data["kp"][mask, :, 2]
    keypoints[:, :, :2] = (
        xy / (192, 256) * geo["scale"][:, None]
        + geo["center"][:, None]
        - 0.5 * geo["scale"][:, None]
    )
    if change_network == change_frame:
        np.testing.assert_array_equal(keypoints[~mask], data["kp"][~mask])
        np.testing.assert_array_equal(
            keypoints[mask], (new_data if change_network else data)["kp"][mask]
        )
    d = {k: geo[k] for k in ("ids", "score", "bbox", "area")}
    d["kp"] = keypoints
    with TemporaryDirectory(dir=ROOT) as temp:
        label = f"exploratory-{p['s16']}-{candidate['s16']}-{int(change_frame)}-{int(change_network)}"
        return official(Path(temp), d, label)["AP"]


def main():
    if lock() != read(HERE / "sources.json"):
        raise ValueError("Changed system")
    control = load("compact")
    keys = control[-1]
    counts = Counter(keys)
    keep = np.array([counts[k] == 1 for k in keys])
    if not np.any(keep):
        raise ValueError("No unique correspondences")
    rows = []
    for seed in SEEDS:
        tested = load(name(seed, "crop"))
        for other in ("equal", "shuffle", "compact"):
            ref = control if other == "compact" else load(name(seed, other))
            for run in (ref, tested):
                if run[-1] != keys or any(
                    run[0][k] != control[0][k]
                    for k in ("manifest", "qms", "batch", "joint_group")
                ):
                    raise ValueError("Changed frame IDs, confidences or pose model")
            a = ref[0]["scores"]["AP"]
            b, c, d = [
                intervention(ref, tested, keep, g, n)
                for g, n in [(True, False), (False, True), (True, True)]
            ]
            full = tested[0]["scores"]["AP"]
            geom = ((b - a) + (d - c)) / 2
            pose = ((c - a) + (d - b)) / 2
            if abs(geom + pose - (d - a)) > 1e-10:
                raise ArithmeticError("Non-additive decomposition")
            switched = (ref[3]["selected"][keep] != tested[3]["selected"][keep]).mean()
            rows.append(
                [
                    seed,
                    other,
                    a,
                    b,
                    c,
                    d,
                    full,
                    geom,
                    pose,
                    d - a,
                    full - d,
                    switched * 100,
                ]
            )
            print(
                seed,
                other,
                round(geom, 4),
                round(pose, 4),
                round(full - d, 4),
                flush=True,
            )
    target = ROOT / "paths.csv"
    write_csv(
        target,
        [
            "seed",
            "reference",
            "original",
            "geometry_only",
            "network_only",
            "both",
            "full_AP",
            "geometry_share",
            "network_share",
            "sum",
            "ties",
            "cell_change_pct",
        ],
        rows,
    )
    write(
        ROOT / "paths.json",
        {
            "code": sha(Path(__file__)),
            "kept": int(keep.sum()),
            "ties": int((~keep).sum()),
            "scores": sha(ROOT / "scores.csv"),
            "results": sha(target),
        },
    )


if __name__ == "__main__":
    main()
