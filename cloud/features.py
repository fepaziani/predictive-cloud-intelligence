"""One row per future 5-minute window. Only completed windows are observable."""

import json
from pathlib import Path

import numpy as np

from .ingest import digest

DAY = 288
HORIZONS = (1, 3, 12)


def load():
    file = Path("data/minutes.csv")
    manifest = json.loads(Path("data/manifest.json").read_text())
    if digest(file) != manifest["aggregate"]:
        raise ValueError("Trace hash mismatch")
    keys = file.open().readline().strip().split(",")[1:]
    arr = np.loadtxt(file, delimiter=",", skiprows=1, dtype=np.int64)
    if (
        arr.shape != (20160, len(keys) + 1)
        or not np.array_equal(arr[:, 0], np.arange(20160))
        or arr[:, 1:].min() < 0
    ):
        raise ValueError("Invalid timeline")
    if dict(zip(keys, arr[:, 1:].sum(0).tolist())) != manifest["totals"]:
        raise ValueError("Count drift")
    bins = arr[:, 1:].reshape(-1, 5, len(keys)).sum(1)
    return dict(all=bins.sum(1), **dict(zip(keys, bins.T)))


def matrix(y, t, h):
    end = t - h
    if min(end) < DAY or min(t) < DAY or h not in HORIZONS:
        raise ValueError("History or horizon")
    v = y[end]
    prior = y[t - DAY]
    w = y[end[:, None] - np.arange(12)]
    angle = (t % DAY) * (2 * np.pi / DAY)
    return np.column_stack(
        [
            v,
            y[end - 1],
            y[end - 2],
            y[end - 6],
            prior,
            w.mean(1),
            w.std(1),
            w[:, :3].mean(1),
            v - y[end - 1],
            v + prior - y[end - DAY],
            np.sin(angle),
            np.cos(angle),
        ]
    ).astype("float32")
