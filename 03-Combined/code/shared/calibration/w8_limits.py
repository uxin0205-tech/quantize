"""Exploratory simultaneous differences to W8 on two independent image collections."""

import numpy as np


def simultaneous(points, draws, probability=0.975):
    """Absolute centered maximum, scaled by fixed paired bootstrap standard errors.

    First row is the control. All rows for one metric must share resampled images.
    The two metrics use separate critical values so no coupling of random draws
    across collections is assumed. Exact repeated rows have no effect on maxima.
    """
    points = np.asarray(points, dtype=np.float64)
    draws = np.asarray(draws, dtype=np.float64)
    if (
        points.ndim != 1
        or draws.ndim != 2
        or len(draws) != len(points)
        or len(points) == 0
        or draws.shape[1] < 2
        or not np.isfinite(points).all()
        or not np.isfinite(draws).all()
        or not 0 < probability < 1
    ):
        raise ValueError("Invalid bootstrap inputs")
    samples = draws - draws[0]
    means = points - points[0]
    se = samples.std(axis=1, ddof=1)
    errors = np.abs(samples - means[:, None])
    active = se > 0
    if (errors[~active] != 0).any():
        raise ValueError("Indeterminate constant contrast")
    t = np.divide(errors, se[:, None], out=np.zeros_like(errors), where=active[:, None])
    maxima = t.max(axis=0)
    c = float(np.quantile(maxima, probability, method="higher"))
    radius = se * c
    # Verify coverage on the finite grid, including ties at the selected order statistic.
    inside = np.sum(np.all(errors <= radius[:, None] + 1e-12, axis=0))
    if inside < probability * draws.shape[1]:
        raise ArithmeticError("Invalid maximum quantile")
    return {
        "critical": c,
        "probability": probability,
        "inside": int(inside),
        "varying": int(active.sum()),
        "draws": int(draws.shape[1]),
    }, np.column_stack((means, se, means - radius, means + radius))


def attach_limits(rows, ap, pck):
    if rows[0]["id"] != "resident/w8":
        raise ValueError("W8 control missing")
    result = {}
    for metric, draws in (("AP", ap), ("test", pck)):
        meta, table = simultaneous([row[metric] for row in rows], draws)
        for row, (delta, se, lower, upper) in zip(rows, table.tolist(), strict=True):
            row.update(
                {
                    metric + "_vs_w8": delta,
                    metric + "_paired_se": se,
                    metric + "_w8_simultaneous_low": lower,
                    metric + "_w8_simultaneous_high": upper,
                    metric + "_loss_upper": -lower if lower else 0.0,
                }
            )
        result[metric] = meta
    return result
