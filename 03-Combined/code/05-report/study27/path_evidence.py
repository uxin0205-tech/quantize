"""Exploratory paired comparisons of previously scored, fixed COCO checkpoints."""

import numpy as np

from .comparison import matrix
from .materials import legacy
from .share import SHARE, C, save_table

A = "w8-w8"
B = "w8-w6467"
D = "compact-w8"
E = "compact-w6467"
F = "balanced-w6467"

# A change is the difference between the specified fixed checkpoints, not
# a comparison of independent training seeds or a prospective superiority test.
FAMILIES = {
    "cross": [
        ("pose_given_w8_yolo", B, A),
        ("pose_given_compact_yolo", E, D),
        ("yolo_given_w8_pose", D, A),
        ("yolo_given_6467_pose", E, B),
        ("interaction", E, D, A, B),
    ],
    "yolo": [
        ("T4_minus_" + m, E, i + "-w6467")
        for m, i in [
            ("W4", "ynw4"),
            ("LSQ4", "ynlsq4"),
            ("SD4", "ynsd4"),
            ("LSSD4", "ynlssd4"),
            ("F4", "ynf4"),
            ("J4", "yj4"),
            ("H4", "yh4"),
            ("N4", "yn4"),
            ("L4", "yl4"),
        ]
    ],
    "mamba": [
        ("scan_" + m + "_minus_T4", "compact-" + key, "compact-table4")
        for m, key in [
            ("M4", "bit-combined"),
            ("F4", "mchoice"),
            ("SD4", "mscan"),
            ("LSSD4", "mscanls"),
        ]
    ]
    + [
        ("TMF_minus_TMT", "compact-mstart", "compact-bit-combined"),
        ("TMF_minus_TTT", "compact-mstart", "compact-table4"),
    ],
    "joint": [
        ("compact_minus_all_T4_YOLO", E, "yfour-w6467"),
        ("7477_minus_6466", F, E),
        ("7477_minus_W8", F, B),
        ("7477_6467_minus_original", F, "reference"),
        ("7477_6467_minus_W8_pair", F, A),
    ],
}


def contrasts(groups):
    ids = list(
        dict.fromkeys(k for v in groups.values() for _, *terms in v for k in terms)
    )
    baseline = {r["id"]: r for r in legacy()["AP"]}
    values = matrix([baseline[k] for k in ids])[:, :, 0]
    index = {k: i for i, k in enumerate(ids)}
    output = []
    for family, rows in groups.items():
        terms = np.zeros((len(rows), len(ids)))
        for t, (_, *keys) in enumerate(rows):
            if len(keys) not in (2, 4) or len(set(keys)) != len(keys):
                raise ValueError("Bad contrast")
            for j, k in enumerate(keys):
                terms[t, index[k]] = (-1) ** j
        draws = terms @ values
        max_error = np.abs(draws[:, 1:] - draws[:, 0:1]).max(axis=0)
        cutoff = np.quantile(max_error, 0.95)
        for row, v in zip(rows, draws, strict=True):
            key, *names = row
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            output.append(
                {
                    "family": family,
                    "contrast": key,
                    "plus": " | ".join(names[::2]),
                    "minus": " | ".join(names[1::2]),
                    "delta_Pose_AP": v[0],
                    "low95": lo,
                    "high95": hi,
                    "family_size": len(rows),
                    "simultaneous_low95": v[0] - cutoff,
                    "simultaneous_high95": v[0] + cutoff,
                    "draws": len(v) - 1,
                    "image_seed": 1213,
                }
            )
            print(
                key,
                *(f"{x:+.3f}" for x in (v[0], lo, hi, v[0] - cutoff, v[0] + cutoff)),
            )
    return output


def main():
    save_table(SHARE / C / "data/path-pairs.csv", contrasts(FAMILIES))


if __name__ == "__main__":
    main()
