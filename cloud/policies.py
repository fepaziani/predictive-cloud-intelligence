"""Replay decisions taken before the target bin. All prices are scenario inputs."""

import numpy as np


def metrics(actual, predicted):
    diff = predicted - actual
    return {
        "mae": float(abs(diff).mean()),
        "wape": float(abs(diff).sum() / actual.sum()),
        "bias": float(diff.sum() / actual.sum()),
    }


def simulate(actual, cap):
    gap = np.maximum(0, actual - cap)
    return {
        "unit_hours": float(cap.sum() / 12),
        "shortfall": int(gap.sum()),
        "miss_rate": float(gap.sum() / actual.sum()),
        "overloads": int((gap > 0).sum()),
        "utilization": float(np.minimum(actual, cap).sum() / cap.sum()),
    }


def schedule(base, margin, unit):
    return np.maximum(1, np.ceil((np.asarray(base) + margin) / unit)).astype(int)


def compare(actual, prev, pred, cal, unit, q):
    # Give both responsive policies a one-sided residual allowance at the same level.
    def reserve(v):
        return max(0, float(np.quantile(v, q, method="higher")))

    fixed = reserve(actual[cal])
    margins = {
        "static": fixed,
        "reactive": reserve((actual - prev)[cal]),
        "predictive": reserve((actual - pred)[cal]),
    }
    caps = {
        k: schedule(x, margins[k], unit)
        for k, x in [
            ("static", np.zeros_like(actual)),
            ("reactive", prev),
            ("predictive", pred),
        ]
    }
    return caps, margins
