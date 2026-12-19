"""Frozen candidates, temporal selection, calibration and prospective replay."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from xgboost import XGBRegressor

from .features import DAY, HORIZONS, load, matrix
from .ingest import digest
from .policies import compare, metrics, simulate


def learn(x, y, n):
    tree = XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        random_state=41,
        n_jobs=1,
        tree_method="hist",
        objective="reg:absoluteerror",
    )
    tree.fit(x[:n], y[:n])
    mu = x[:n].mean(0)
    scale = np.maximum(x[:n].std(0), 1e-5)
    z = torch.tensor((x - mu) / scale, dtype=torch.float32)
    div = float(max(y[:n].std(), 1))
    target = torch.tensor((y[:n] - x[:n, 0]) / div, dtype=torch.float32)
    torch.manual_seed(41)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(90):
        opt.zero_grad()
        loss = nn.functional.l1_loss(net(z[:n]).squeeze(1), target)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        residual = net(z).squeeze(1).numpy() * div
    preds = {
        "persistence": x[:, 0],
        "daily": x[:, 4],
        "adjusted": x[:, 9],
        "xgb": tree.predict(x),
        "mlp": x[:, 0] + residual,
    }
    params = {
        "mu": mu.tolist(),
        "scale": scale.tolist(),
        "div": div,
        "layers": [
            (l.weight.detach().tolist(), l.bias.detach().tolist())
            for l in net
            if isinstance(l, nn.Linear)
        ],
    }
    return (
        {k: np.maximum(0, np.rint(v)).astype(np.int64) for k, v in preds.items()},
        tree,
        params,
    )


def train():
    torch.set_num_threads(1)
    dest = Path("work/model")
    dest.mkdir(parents=True, exist_ok=True)
    src = load()
    card = {"data_hash": digest("data/minutes.csv"), "streams": {}}
    rows = {}
    for name, y in src.items():
        print("stream", name, flush=True)
        t = np.arange(DAY + max(HORIZONS), len(y))
        actual = y[t]
        cal = (t >= 9 * DAY) & (t < 11 * DAY)
        test = t >= 11 * DAY
        hist = {}
        info = {"models": {}}
        for h in HORIZONS:
            x = matrix(y, t, h)
            n = int((t <= 8 * DAY - h).sum())
            val = (t >= 8 * DAY) & (t <= 9 * DAY - h)
            preds, tree, params = learn(x, actual, n)
            scores = {k: metrics(actual[val], v[val])["wape"] for k, v in preds.items()}
            key = min(scores, key=scores.get)
            label = str(5 * h)
            info["models"][label] = {
                "choice": key,
                "validation": scores,
                "test": {k: metrics(actual[test], v[test]) for k, v in preds.items()},
            }
            pred = preds[key]
            hist[label] = pred[test].tolist()
            if key == "xgb":
                tree.save_model(dest / f"{name}-{label}.json")
            if key == "mlp":
                (dest / f"{name}-{label}.json").write_text(json.dumps(params))
            if h == 1:
                baseline = preds["persistence"]
                forecast = pred
        unit = max(1, int(np.ceil(np.median(actual[t < 8 * DAY]) / 40)))
        residual = abs(actual - forecast)
        limit = float(np.quantile(residual[cal], 0.99, method="higher"))
        info.update(
            unit=unit,
            limit=limit,
            calibration_mae=float(residual[cal].mean()),
            alerts=int((residual[test] > limit).sum()),
            policies={},
        )
        for q in (90, 95, 99):
            caps, margins = compare(actual, baseline, forecast, cal, unit, q / 100)
            report = {
                k: simulate(actual[test], v[test] * unit) for k, v in caps.items()
            }
            for result in report.values():
                result["unit_hours"] /= unit
            risk = (actual > caps["static"] * unit) & test
            info["policies"][str(q)] = {
                "results": report,
                "margins": margins,
                "static_risk": int(risk.sum()),
                "anticipated": int((risk & (forecast > caps["static"] * unit)).sum()),
                "covered": int((risk & (actual <= caps["predictive"] * unit)).sum()),
            }
        card["streams"][name] = info
        rows[name] = {
            "real": actual[test].tolist(),
            "previous": baseline[test].tolist(),
            "pred": hist,
        }
    (dest / "card.json").write_text(json.dumps(card, indent=2) + "\n")
    (dest / "replay.json").write_text(json.dumps(rows, separators=(",", ":")))
    manifest = {
        f.name: digest(f)
        for f in sorted(dest.glob("*.json"))
        if f.name != "manifest.json"
        and (
            f.stem in ("replay", "card")
            or card["streams"][f.stem.split("-")[0]]["models"][f.stem.split("-")[1]][
                "choice"
            ]
            in ("xgb", "mlp")
        )
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return card


def register(card):
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    mlflow.set_tracking_uri("sqlite:///work/registry.db")
    mlflow.set_experiment("azure-capacity")
    with mlflow.start_run() as r:
        mlflow.log_params(
            {
                "trace": card["data_hash"],
                "seed": 41,
                "train_until_day": 8,
                "select_day": 9,
                "calibrate_days": "10-11",
                "test_days": "12-14",
            }
        )
        for s, info in card["streams"].items():
            for h, m in info["models"].items():
                mlflow.log_param(f"{s}.{h}", m["choice"])
                mlflow.log_metric(f"{s}.{h}.wape", m["test"][m["choice"]]["wape"])
        mlflow.log_artifacts("work/model", artifact_path="bundle")
        c = mlflow.MlflowClient()
        if not c.search_registered_models(filter_string="name = 'azure-demand'"):
            c.create_registered_model("azure-demand")
        v = c.create_model_version(
            "azure-demand", mlflow.get_artifact_uri("bundle"), r.info.run_id
        )
        print("MLflow version", v.version)


if __name__ == "__main__":
    register(train())
