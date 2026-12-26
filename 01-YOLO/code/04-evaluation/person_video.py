"""Score agreement against release 06 after its official class-specific postprocessing."""

import importlib
import os
import sys

import numpy as np
import torch

from adaptive.resident_measure import standalone
from score_integer import rows_to_units

from .person import S, frames
from .protocol import PUB, RUN, SOURCE, SYSTEM, TRUTH, read, sha, write
from .runtime import verify_tree


def geometry():
    os.environ["YOLO_CONFIG_DIR"] = str(RUN / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(RUN / "mpl")
    sys.path[:0] = [str(SYSTEM / "yolo_part"), str(SYSTEM)]
    from predict import decoded_frame, operating_point, small_ball_rule
    from run_single_view import LAB, lab_module

    digest = SOURCE["s16"][1]
    if (
        operating_point("s16", digest) != (0.275, None)
        or small_ball_rule("s16", digest) is not None
    ):
        raise ValueError("Changed operating point")
    lab = lab_module(LAB)

    def decode(i, image, out, geom):
        scores = {k: [rows_to_units(t).cpu()] for k, t in out.items()}
        return decoded_frame(i, image, scores, geom, lab, ball_threshold=0.275)

    return decode


def assignment(cost):
    """Rectangular minimum cost assignment by shortest augmenting paths."""
    if cost.shape[0] > cost.shape[1]:
        j, i = assignment(cost.T)
        return i, j
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    matched = np.zeros(m + 1, dtype=np.int64)
    parent = np.zeros(m + 1, dtype=np.int64)
    for start in range(1, n + 1):
        matched[0] = start
        used = np.zeros(m + 1, dtype=bool)
        best = np.full(m + 1, np.inf)
        j = 0
        while matched[j]:
            used[j] = True
            i = matched[j]
            step = np.inf
            nxt = 0
            for k in range(1, m + 1):
                if used[k]:
                    continue
                residual = cost[i - 1, k - 1] - u[i] - v[k]
                if residual < best[k]:
                    best[k], parent[k] = residual, j
                if best[k] < step:
                    step, nxt = best[k], k
            if not np.isfinite(step):
                raise ValueError("Non-finite assignment cost")
            u[matched[used]] += step
            v[used] -= step
            best[~used] -= step
            j = nxt
        while j:
            matched[j] = matched[parent[j]]
            j = parent[j]
    cols = np.flatnonzero(matched[1:])
    return matched[cols + 1] - 1, cols


def matches(a, b):
    if not a or not b:
        return []
    left = np.array([x["bbox"] for x in a])[:, None, :]
    right = np.array([x["bbox"] for x in b])[None, :, :]
    wh = (
        np.minimum(left[..., 2:], right[..., 2:])
        - np.maximum(left[..., :2], right[..., :2])
    ).clip(min=0)

    def area(z):
        return (z[..., 2:] - z[..., :2]).prod(-1)

    common = wh.prod(-1)
    metric = common / (area(left) + area(right) - common).clip(min=1e-12)
    priority = metric + (metric >= 0.5) * (1 + min(metric.shape))
    i, j = assignment(-priority)
    return [
        (int(k), int(v), float(metric[k, v]))
        for k, v in zip(i, j, strict=True)
        if metric[k, v] >= 0.5
    ]


def compare(reference, rows):
    result = {}
    for key in ("persons", "balls", "bats"):
        a = b = 0
        pairs = []
        for original, current in zip(reference, rows, strict=True):
            if original["frame_index"] != current["frame_index"]:
                raise ValueError("Frame mismatch")
            a += len(original[key])
            b += len(current[key])
            pairs.extend(matches(original[key], current[key]))
        result[key] = {
            "reference": a,
            "predicted": b,
            "paired": len(pairs),
            "agreement_F1": 200 * len(pairs) / max(a + b, 1),
            "mean_matched_IoU": float(np.mean([p[2] for p in pairs]))
            if pairs
            else None,
        }
    return result


@torch.inference_mode()
def main():
    os.environ["DISABLE_PTXAS_OPT"] = "1"
    folder = PUB / "06-s16"
    verify_tree(folder)
    decode = geometry()
    ref = read(TRUTH)
    doc = {
        "reference": sha(TRUTH),
        "manifest": sha(folder / "SHA256SUMS"),
        "profiles": {},
        "frames": len(ref),
    }
    with standalone(folder) as infer:
        cli = importlib.import_module("stream_infer")
        spec = cli.options(folder)
        doc["chosen"] = spec["default"]
        for name in dict.fromkeys(
            ["w8", "compact", "research", "parent", "occupancy", spec["default"]]
        ):
            dst = S / "video" / (name + ".json")
            if not dst.exists():
                model = cli.load_model(name, folder)
                rows = []
                for i, frame, rgb, geom in frames():
                    with infer.IntegersOnly():
                        out = model(torch.from_numpy(rgb).cuda()[None])
                    rows.append(decode(i, frame, out, geom))
                    if i % 50 == 0:
                        print(name, i, flush=True)
                write(dst, rows)
                del model
            rows = read(dst)
            doc["profiles"][name] = {
                "sha256": sha(dst),
                "agreement": compare(ref, rows),
            }
            print(name, doc["profiles"][name], flush=True)
    write(S / "video.json", doc)


if __name__ == "__main__":
    main()
