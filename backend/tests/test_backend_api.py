import io
import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend import main, service
from frontend.api_client import _restore_index_timezone, _restore_timestamp_timezone


class FakeModel:
    max_context = 64

    def predict(self, context, horizon, nonnegative):
        prediction = np.repeat(float(context[-1]), horizon)
        return prediction, prediction - 1, prediction + 1


def test_frontend_restores_local_timezone_from_api_payloads():
    utc_values = ["2025-03-30T00:00:00+00:00", "2025-03-30T01:00:00+00:00"]
    indexed = pd.DataFrame({"calls": [1, 2]}, index=utc_values)
    tabular = pd.DataFrame({"timestamp": utc_values})

    restored_index = _restore_index_timezone(indexed, "Europe/Paris")
    restored_table = _restore_timestamp_timezone(tabular, "Europe/Paris")

    assert str(restored_index.index.tz) == "Europe/Paris"
    assert list(restored_index.index.hour) == [1, 3]
    assert list(restored_table["timestamp"].dt.hour) == [1, 3]


def test_setup_api_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "SETUPS_DIR", str(tmp_path))
    client = TestClient(main.app)
    body = {
        "filename": "history.csv",
        "columns": ["timestamp", "calls"],
        "values": {"time_column": "timestamp", "targets": ["calls"]},
    }

    saved = client.post("/api/setups", json=body)
    found = client.get(
        "/api/setups",
        params={
            "filename": "history.csv",
            "columns": '["timestamp", "calls"]',
        },
    )
    deleted = client.delete("/api/setups", params={"filename": "history.csv"})

    assert saved.status_code == 200
    assert found.status_code == 200
    assert found.json()["values"] == body["values"]
    assert deleted.json() == {"deleted": True}


def test_forecast_api_preserves_forecasting_and_saved_job_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "JOBS_DIR", str(tmp_path))
    monkeypatch.setattr(service, "JOBS_DIR", str(tmp_path))
    monkeypatch.setattr(service, "load_model", lambda path, device: FakeModel())

    index = pd.date_range("2025-01-01", periods=120, freq="h", tz="UTC")
    values = (np.arange(len(index)) % 11 + 10).astype(float)
    rows = [
        {"timestamp": stamp.isoformat(), "calls": value}
        for stamp, value in zip(index, values)
    ]
    calendar = {
        "weekdays": list(range(7)),
        "open_hour": 0.0,
        "close_hour": 24.0,
        "country": "",
        "subdivision": "",
        "close_holidays": False,
        "closed_dates": [],
    }
    settings = {
        "calls": {
            "kind": "count",
            "unit": "calls",
            "policy": "reject",
            "nonnegative": True,
        }
    }
    client = TestClient(main.app)
    config = client.get("/api/config")
    inspection = client.post(
        "/api/inspection",
        json={
            "data": rows,
            "time_column": "timestamp",
            "timezone": "UTC",
            "date_format": "",
        },
    )
    assert config.status_code == 200
    assert config.json()["max_forecast_horizon"] == 2048
    assert inspection.status_code == 200
    assert inspection.json()["inferred_frequency"] == "1h"

    preparation_response = client.post(
        "/api/preparations",
        json={
            "data": rows,
            "time_column": "timestamp",
            "targets": ["calls"],
            "date_format": "",
            "timezone": "UTC",
            "frequency": "1h",
            "calendar": calendar,
            "settings": settings,
        },
    )
    assert preparation_response.status_code == 200, preparation_response.text
    preparation = preparation_response.json()
    assert preparation["closed_rows"] == 0
    assert preparation["closed_holidays"] == 0
    assert preparation["cutoff"] == 96
    assert preparation["test_length"] == 24

    def records(value):
        frame = pd.read_json(io.StringIO(value), orient="split")
        frame.index.name = "timestamp"
        return json.loads(frame.reset_index().to_json(orient="records", date_format="iso"))

    payload = {
        "filename": "history.csv",
        "signature": "test-signature",
        "history": records(preparation["history"]),
        "prepared": records(preparation["prepared"]),
        "quality": records(preparation["quality"]),
        "settings": settings,
        "frequency": "1h",
        "horizon": 3,
        "configuration": {
            "timezone": "UTC",
            "context_fraction": 0.8,
            "calendar": calendar,
            "holiday_effects": False,
        },
    }

    response = client.post("/api/forecasts", json=payload)

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    future = pd.read_json(io.StringIO(result["future"]), orient="split")
    assert list(pd.to_datetime(future["timestamp"])) == list(
        pd.date_range(index[-1] + pd.Timedelta(hours=1), periods=3, freq="h")
    )
    assert response.json()["job_save_error"] is None

    jobs = client.get("/api/jobs").json()
    assert len(jobs) == 1
    job_id = jobs[0]["id"]
    assert client.get(f"/api/jobs/{job_id}").status_code == 200
    assert client.get(f"/api/jobs/{job_id}/archive").status_code == 200
    assert client.delete(f"/api/jobs/{job_id}").json() == {"deleted": True}
