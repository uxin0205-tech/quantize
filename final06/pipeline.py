"""One pass through both frozen integer models with 06's crop and evaluation transforms."""

import os

import numpy as np
import torch

from .person_video import matches
from .pose_check import crops
from .pose_video import evaluate, geometry
from .protocol import PUB, RUN, TRUTH, read, sha, write


def main():
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    pick = read(RUN / "s16/video.json")
    detector = pick["chosen"]
    src = RUN / "s16/video" / (detector + ".json")
    if pick["profiles"][detector]["sha256"] != sha(src):
        raise ValueError("Detector output changed")
    rows = read(src)
    teacher = read(TRUTH)
    n = sum(len(r["persons"]) for r in rows)
    rgb, ids = crops(n, src)
    root = PUB / "06-m04-qat"
    label = read(root / "fixtures.json")["default"]
    arrays, checks = evaluate(root, label, torch.from_numpy(rgb).cuda())
    # Coordinate transformation is part of the video score, outside the two models.
    for (i, k), xy, score in zip(ids, arrays["xy"], arrays["score"], strict=True):
        rows[i]["persons"][k]["keypoints"] = np.column_stack(
            (xy.astype(np.float64) / 128, score.astype(np.float64) / 32768)
        ).tolist()
    inverse, pts = geometry(rows, ids)
    pts[:, :, :2] = (
        np.einsum("nji,nki->nkj", inverse[:, :, :2], pts[:, :, :2])
        + inverse[:, None, :, 2]
    )
    for (i, k), v in zip(ids, pts, strict=True):
        rows[i]["persons"][k]["keypoints"] = v.tolist()
    diffs = []
    for ref, out in zip(teacher, rows, strict=True):
        for a, b, _ in matches(ref["persons"], out["persons"]):
            p = np.array(ref["persons"][a]["keypoints"])
            q = np.array(out["persons"][b]["keypoints"])
            diffs.extend(np.linalg.norm(p[:, :2] - q[:, :2], axis=-1).tolist())
    if (
        not diffs
        or len(diffs)
        != 17 * pick["profiles"][detector]["agreement"]["persons"]["paired"]
    ):
        raise ValueError("Unexpected number of matched joints")
    write(RUN / "video_06.json", rows)
    write(
        RUN / "pipeline.json",
        {
            "s16": detector,
            "m04": label,
            "frames": len(rows),
            "persons": n,
            "keypoints": 17 * n,
            "matched_joints": len(diffs),
            "median_px": float(np.median(diffs)),
            "p90_px": float(np.percentile(diffs, 90)),
            "integer_hashes": checks,
            "reference": sha(TRUTH),
            "file": sha(RUN / "video_06.json"),
        },
    )


if __name__ == "__main__":
    main()
