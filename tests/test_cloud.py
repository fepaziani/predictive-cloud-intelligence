import numpy as np
import pytest
from fastapi.testclient import TestClient

from cloud.api import app, infer, rows, streams
from cloud.features import DAY, load, matrix
from cloud.policies import schedule

client = TestClient(app)
data = load()


def test_trace():
    assert data["all"].sum() == 12495810846
    assert len(data["all"]) == 4032


@pytest.mark.parametrize("s", list(streams))
def test_predictions(s):
    y = data[s]
    t = np.arange(11 * DAY, len(y))
    assert y[t].tolist() == rows[s]["real"]
    for label in ("5", "15", "60"):
        h = int(label) // 5
        x = matrix(y, t, h)
        assert np.array_equal(x[:1], matrix(y[: t[0] - h + 1], t[:1], h))
        np.testing.assert_allclose(
            infer(s, label, x), rows[s]["pred"][label], rtol=0, atol=1
        )
    for p in streams[s]["policies"].values():
        for k, b in [
            ("reactive", y[t - 1]),
            ("static", np.zeros(len(t))),
            ("predictive", rows[s]["pred"]["5"]),
        ]:
            units = schedule(b, p["margins"][k], streams[s]["unit"])
            assert units.sum() / 12 == pytest.approx(p["results"][k]["unit_hours"])
            assert (
                sum(units * streams[s]["unit"] < y[t]) == p["results"][k]["overloads"]
            )


def test_api():
    for route in ("/", "/health", "/metrics", "/api/replay"):
        assert client.get(route).status_code == 200
    for history in ([], [0] * 288, [0] * 288 + [True], [0] * 288 + [-1]):
        assert (
            client.post("/api/forecast", json={"history": history}).status_code == 422
        )
    for h in (1, 3, 12):
        start = 11 * DAY - h - 288
        r = client.post(
            "/api/forecast",
            json={
                "history": data["all"][start : start + 289].tolist(),
                "first_slot": start % 288,
            },
        )
        assert (
            abs(r.json()["windows"][str(h * 5)] - rows["all"]["pred"][str(h * 5)][0])
            <= 1
        )
