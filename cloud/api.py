"""Serve frozen predictors and a replay. No connection to cloud control planes."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from .features import DAY, matrix
from .ingest import digest
from .policies import schedule

root = Path(__file__).resolve().parents[1]
base = root / "bundle"
manifest = json.loads((base / "manifest.json").read_text())
for filename, sha in manifest.items():
    if Path(filename).name != filename or digest(base / filename) != sha:
        raise ValueError("Bundle integrity failure")


def read(name):
    if name not in manifest:
        raise ValueError(name)
    return json.loads((base / name).read_text())


card = read("card.json")
if card["data_hash"] != digest(root / "data/minutes.csv"):
    raise ValueError("Trace mismatch")
streams = card["streams"]
rows = read("replay.json")
version = digest(base / "manifest.json")[:12]
app = FastAPI(title="Predictive Cloud Intelligence", version=version)
latency = Histogram("forecast_seconds", "Inference including cold load", ["stream"])
err = Gauge(
    "replay_wape",
    "Historical weighted absolute percentage error, fraction",
    ["stream", "minutes"],
)
drift = Gauge(
    "replay_error_ratio", "Last 12 windows MAE divided by calibration MAE", ["stream"]
)
alerts = Gauge("replay_alerts", "Historical errors above P99", ["stream"])
for key, v in streams.items():
    for label, m in v["models"].items():
        err.labels(key, label).set(m["test"][m["choice"]]["wape"])
    alerts.labels(key).set(v["alerts"])
    delta = np.array(rows[key]["real"]) - rows[key]["pred"]["5"]
    drift.labels(key).set(abs(delta[-12:]).mean() / v["calibration_mae"])


@lru_cache(maxsize=24)
def model(name):
    if name not in manifest:
        raise ValueError("Missing model")
    if "layers" in read(name):
        return read(name)
    from xgboost import Booster

    b = Booster()
    b.load_model(base / name)
    b.set_param({"nthread": 1})
    return b


def infer(stream, label, x):
    key = streams[stream]["models"][label]["choice"]
    if key in ("daily", "persistence", "adjusted"):
        y = x[:, {"daily": 4, "persistence": 0, "adjusted": 9}[key]]
    else:
        obj = model(f"{stream}-{label}.json")
        if key == "xgb":
            y = obj.inplace_predict(x)
        else:

            def arr(v):
                return np.asarray(v, dtype=np.float32)

            z = (x - arr(obj["mu"])) / arr(obj["scale"])
            for i, (w, b) in enumerate(obj["layers"]):
                z = z @ arr(w).T + arr(b)
                if i + 1 < len(obj["layers"]):
                    z = np.maximum(z, 0)
            y = x[:, 0] + obj["div"] * z.ravel()
    return np.maximum(0, np.rint(y)).astype(np.int64)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stream: str = "all"
    history: list[Annotated[int, Field(ge=0, le=10**9, strict=True)]] = Field(
        min_length=289,
        max_length=4032,
        description="Consecutive completed five-minute counts, oldest first.",
    )
    first_slot: int = Field(
        default=0,
        ge=0,
        lt=288,
        strict=True,
        description="First observation slot in the day, midnight = 0",
    )
    reserve: Literal[90, 95, 99] = 95


@app.post("/api/forecast")
def forecast(r: Request):
    if r.stream not in streams:
        raise HTTPException(422, "Unknown stream")
    info = streams[r.stream]
    with latency.labels(r.stream).time():
        y = np.asarray(r.history)
        pred = {}
        for label in info["models"]:
            h = int(label) // 5
            t = len(y) - 1 + h
            x = matrix(y, np.array([t]), h)
            angle = ((t + r.first_slot) % DAY) * (2 * np.pi / DAY)
            x[0, -2:] = [np.sin(angle), np.cos(angle)]
            pred[label] = int(infer(r.stream, label, x)[0])
        units = schedule(
            pred["5"],
            info["policies"][str(r.reserve)]["margins"]["predictive"],
            info["unit"],
        )
        return {
            "version": version,
            "windows": pred,
            "units_next_5min": int(units),
            "completions_per_unit": info["unit"],
        }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/health")
def health():
    return {"status": "ok", "version": version}


@app.get("/api/replay")
def replay():
    return {"streams": streams, "rows": rows, "version": version}


def page():
    return (
        (root / "dashboard/index.html")
        .read_text()
        .replace(
            "/*SNAPSHOT*/",
            json.dumps(replay(), separators=(",", ":")).replace("<", r"\u003c"),
        )
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return page()


if __name__ == "__main__":
    Path("Predictive-Cloud.html").write_text(page())
