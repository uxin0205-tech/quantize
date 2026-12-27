"""Matched left/right joints on the same person. See SIDES.md for the estimand."""

from itertools import islice
from math import ceil
from pathlib import Path

import numpy as np

from final06.protocol import read, sha
from study_plots import COLOR, INK, LIGHT, NOTE, ORANGE, canvas, label

from .external_results import (
    DRAWS,
    EXP,
    GT,
    PEOPLE,
    RADIUS,
    ROOT,
    SEEDS,
    STUDY,
    N,
    annotations,
    pck_counts,
)
from .resampling import draws
from .share import SHARE, M, save_table, write_figure

NAMES = ("眼", "耳", "肩", "肘", "腕", "髖", "膝", "踝")
SIZES = (0, 0, 1075, 1433, 1213, 752, 732, 507)
BANDS = ("visible", "occluded")


def membership(gt):
    left, right = gt[:, 1::2, 2], gt[:, 2::2, 2]
    person, joint = np.nonzero(
        ((left == 1) & (right == 2)) | ((left == 2) & (right == 1))
    )
    l, r = 2 * joint + 1, 2 * joint + 2
    visible = np.where(left[person, joint] == 2, l, r)
    hidden = l + r - visible
    np.testing.assert_array_equal(gt[person, visible, 2], np.full(len(person), 2))
    np.testing.assert_array_equal(gt[person, hidden, 2], np.full(len(person), 1))
    return person, joint, visible, hidden


def hits(meta, gt, area, who, vis, occ):
    folder = EXP / "scores" / (GT + "-" + meta["pose"])
    receipt = folder / "proof.json"
    path = folder / "outputs.npz"
    if (
        sha(receipt) != meta["proof"]
        or read(receipt)["outputs"] != sha(path)
        or STUDY[meta["pose"]] != (meta["seed"], meta["arm"])
    ):
        raise ValueError("Unexpected GT model or score")
    with np.load(path, allow_pickle=False) as pred:
        counts = pck_counts(pred)
        for key, (h, n) in counts.items():
            if (int(h.sum()), int(n.sum())) != (meta[key + "_hits"], meta[key + "_n"]):
                raise ValueError("Full-set PCK differs from the external report")
        idx = (who[:, None], np.stack([vis, occ], axis=1))
        err = pred["kp"][idx][:, :, :2].astype(float) - gt[idx][:, :, :2]
    return (np.linalg.norm(err, axis=2) <= RADIUS * np.sqrt(area[who, None])).astype(
        np.int64
    )


def tabulate(a, b):
    return {
        "both": int((a & b).sum()),
        "vector_only": int((a & (1 - b)).sum()),
        "scale_only": int((b & (1 - a)).sum()),
        "neither": int(((1 - a) & (1 - b)).sum()),
    }


def rows(images, who, joint, vis, results):
    summary, detail = [], []
    for part in (-1, *np.nonzero(SIZES)[0]):
        keep = joint == part if part >= 0 else np.ones(len(joint), bool)
        size = int(keep.sum())
        record = {
            "part": "全部" if part < 0 else NAMES[part],
            "pairs": size,
            "people": len(np.unique(who[keep])),
            "images": len(np.unique(images[keep])),
            "visible_left": int((vis[keep] % 2 == 1).sum()),
        }
        record["visible_right"] = size - record["visible_left"]
        for i, side in enumerate(BANDS):
            totals = np.zeros(2, dtype=np.int64)
            for seed in SEEDS:
                a, b = (results[seed, mode][keep, i] for mode in ("vector", "scale"))
                cross = tabulate(a, b)
                if (
                    sum(cross.values()) != size
                    or cross["scale_only"] - cross["vector_only"] != (b - a).sum()
                ):
                    raise ValueError("Invalid matched contingency table")
                detail.append(
                    {
                        "part": record["part"],
                        "seed": seed,
                        "side": side,
                        "pairs": size,
                        **cross,
                    }
                )
                totals += np.array([a.sum(), b.sum()])
            rates = 100 * totals.astype(float) / (size * len(SEEDS))
            record[side + "_vector"], record[side + "_scale"] = map(float, rates)
            record[side + "_gain"] = float(rates[1] - rates[0])
        record["difference"] = record["occluded_gain"] - record["visible_gain"]
        summary.append(record)
    return summary, detail


def bootstrap(by_image):
    # Columns are count, then (visible net hits, occluded net hits) for each seed.
    rng = draws(N)
    values = []
    while chunk := list(islice(rng, 200)):
        totals = np.stack(chunk) @ by_image
        if (totals[:, 0] <= 0).any():
            raise ValueError("Resample with zero matched pairs")
        values.append(
            100.0 * (totals[:, 2::2] - totals[:, 1::2]).mean(axis=1) / totals[:, 0]
        )
    return np.concatenate(values)


def by_picture(images, results):
    def count(w=None):
        return np.bincount(images - 1, weights=w, minlength=N).astype(np.int64)

    values = {"pairs": count()}
    for seed in SEEDS:
        net = results[seed, "scale"] - results[seed, "vector"]
        for i, side in enumerate(BANDS):
            values[f"{side}_{seed}"] = count(net[:, i])
    matrix = np.column_stack(list(values.values()))
    if np.any(np.abs(matrix[:, 1:]) > matrix[:, :1]):
        raise ValueError("More net changes than pairs")
    rows = [
        {"image_id": i + 1, **dict(zip(values, row.tolist(), strict=True))}
        for i, row in enumerate(matrix)
    ]
    return matrix, rows


def chart(summary):
    cap = max(
        0.5, ceil(max(abs(r[k + "_gain"]) for r in summary for k in BANDS) * 2) / 2
    )
    zero, half = 608, 167
    x = lambda z: zero + z * half / cap
    p = []
    for j, t in [
        (30, "部位"),
        (152, "配對數"),
        (292, "可見"),
        (387, "遮擋"),
        (900, "遮擋減可見"),
    ]:
        p.append(
            label(j, 116, t, 17, "end" if j not in (30, 900) else "start", NOTE, True)
        )
    for val in (-cap, 0, cap):
        xx = x(val)
        p += [
            f'<line x1="{xx}" x2="{xx}" y1="131" y2="439" stroke="{NOTE if val == 0 else LIGHT}"/>',
            label(xx, 116, "0" if val == 0 else f"{val:+.1f}", 16, "middle", NOTE),
        ]
    for i, r in enumerate(summary):
        yy = 152 + 44 * i
        if i == 0:
            p.append(
                f'<rect x="18" y="{yy - 21}" width="1070" height="42" fill="#ddf3ee" fill-opacity=".64"/>'
            )
        p += [
            label(30, yy + 6, r["part"], 18, bold=True),
            label(152, yy + 6, f"{r['pairs']:,}", 17, "end"),
        ]
        for side, position, col, shift in (
            ("visible", 292, COLOR, -6),
            ("occluded", 387, ORANGE, 6),
        ):
            gain = r[side + "_gain"]
            xx = x(gain)
            p += [
                label(position, yy + 6, f"{gain:+.3f}", 17, "end", col),
                f'<path d="M{zero} {yy + shift} H{xx}" stroke="{col}" stroke-width="3"/>',
                f'<circle cx="{xx}" cy="{yy + shift}" r="4.5" fill="{col}"/>',
            ]
        p.append(label(964, yy + 6, f"{r['difference']:+.3f}", 18, "end", INK, True))
    row = summary[0]
    p += [
        label(
            27,
            468,
            f"整體差值的 95% 區間為 [{row['low95']:+.3f}, {row['high95']:+.3f}] 點。只對整體做 10,000 次影像重抽。各部位只列觀察值。",
            16,
            color=NOTE,
        ),
        label(
            27,
            498,
            "2,613 人來自 1,924 張影像。只看標註框中的左右關節，不能代表所有遮擋情境。",
            16,
            color=NOTE,
        ),
    ]
    return canvas(
        "同一人的左右關節，一側可見、一側被遮擋",
        "人體尺度監督減向量監督的 PCK，單位為百分點。以人框面積平方根的 10% 為命中半徑。",
        522,
        p,
    )


def analyze():
    ids, _, area, gt = annotations()
    who, joint, vis, occ = membership(gt)
    images = ids[who]
    if (len(gt), len(who), len(set(who)), len(set(images))) != (
        PEOPLE,
        5712,
        2613,
        1924,
    ):
        raise ValueError("Matched population differs from SIDES.md")
    np.testing.assert_array_equal(np.bincount(joint, minlength=8), SIZES)
    external = read(ROOT / "external.json")
    meta = [r for r in external["rows"] if r["det"] == GT and r["pose"] in STUDY]
    if (
        len(meta) != 6
        or external["pck_radius"] != RADIUS
        or len({r["inputs"] for r in meta}) != 1
    ):
        raise ValueError("Expected six shared-crop GT records")
    results = {(r["seed"], r["arm"]): hits(r, gt, area, who, vis, occ) for r in meta}
    summary, detail = rows(images, who, joint, vis, results)
    matrix, groups = by_picture(images, results)
    total = matrix.sum(axis=0)
    actual = 100 * (total[2::2] - total[1::2]).mean() / total[0]
    np.testing.assert_allclose(summary[0]["difference"], actual, rtol=0, atol=1.0e-10)
    interval = bootstrap(matrix)
    if len(interval) != DRAWS or not np.isfinite(interval).all():
        raise ValueError("Invalid bootstrap")
    low, high = np.quantile(interval, [0.025, 0.975])
    summary[0].update(
        low95=float(low),
        high95=float(high),
        design_sha256=sha(Path(__file__).with_name("SIDES.md")),
        observations_sha256=sha(ROOT / "external.json"),
    )
    save_table(SHARE / M / "data/paired-sides.csv", summary)
    save_table(SHARE / M / "data/paired-side-counts.csv", detail)
    save_table(ROOT / "paired-side-images.csv", groups)
    save_table(
        ROOT / "paired-side-draws.csv",
        [{"draw": i + 1, "difference": float(v)} for i, v in enumerate(interval)],
    )
    write_figure(M, "paired-sides", chart(summary))
    print(summary[0], flush=True)


if __name__ == "__main__":
    analyze()
