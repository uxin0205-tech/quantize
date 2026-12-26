"""Select reproducible joint-coordinate examples from the fixed transfer measurements."""

import cv2
import numpy as np

from .dev import BASE


def examples(data, pred, ids, matrices):
    joints = slice(7, 11)
    ref = pred[BASE][:, joints]
    labeled = "gt" in ids[0]
    if labeled:
        gt = np.stack([r["gt"] for r in ids])[:, 2:6]
        valid = gt[..., 2] > 0
        side = np.array([r["side"] for r in ids])[:, None]
        baseline = np.linalg.norm(ref - gt[..., :2], axis=-1) / side
    else:
        valid = np.ones(ref.shape[:2], dtype=bool)
        side = 1.0
    all_models = {}
    for k in pred:
        if k == BASE:
            continue
        actual = pred[k][:, joints]
        difference = np.linalg.norm(actual - ref, axis=-1)
        distance = difference / side
        tasks = [("median", valid, 0.5), ("p95", valid, 0.95), ("max", valid, 1.0)]
        if labeled:
            error = np.linalg.norm(actual - gt[..., :2], axis=-1) / side
            tasks.extend(
                [
                    ("lost", valid & (baseline <= 0.1) & (error > 0.1), 1.0),
                    ("gained", valid & (baseline > 0.1) & (error <= 0.1), 1.0),
                ]
            )
        else:
            tasks.append(("confident", data[BASE + "__score"][:, joints] >= 16384, 1.0))
        selections = {}
        for mode, mask, q in tasks:
            eligible = mask.any(1)
            if not eligible.any():
                continue
            max_shift = np.where(mask, distance, -1).max(1)
            pool = eligible.nonzero()[0]
            order = np.argsort(max_shift[pool], kind="stable")
            i = int(pool[order[round((len(pool) - 1) * q)]])
            j = int(np.where(mask[i], distance[i], -1).argmax())
            selected = j + 7

            def item(key, i=i, selected=selected):
                return {
                    "points_q7": data[key + "__xy"][i].tolist(),
                    "score_q15": int(data[key + "__score"][i, selected]),
                    "cell": int(data[key + "__selected"][i, selected]),
                }

            record = {
                "image": int(ids[i]["image"]),
                "person": int(ids[i]["person"]),
                "eligible_people": len(pool),
                "joint": selected,
                "base": item(BASE),
                "model": item(k),
                "pixels": float(difference[i, j]),
            }
            if labeled:
                transform = cv2.invertAffineTransform(matrices[i])
                point = cv2.transform(gt[i, j, None, None, :2], transform)[0, 0]
                vector = cv2.transform(point[None, None], matrices[i])[0, 0]
                if not np.allclose(vector, gt[i, j, :2], rtol=1e-6, atol=1.0e-3):
                    raise ArithmeticError("Annotation transform changed")
                record.update(
                    target=point.tolist(),
                    error_pct=float(100 * error[i, j]),
                    base_error_pct=float(100 * baseline[i, j]),
                    shift_pct=float(distance[i, j] * 100),
                )
            selections[mode] = record
        all_models[k] = selections
    return all_models
