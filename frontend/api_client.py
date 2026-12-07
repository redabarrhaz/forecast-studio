import base64
import io
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd


BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 60
FORECAST_TIMEOUT = 60 * 60


def _restore_index_timezone(frame, timezone_name):
    index_name = frame.index.name or "timestamp"
    if frame.empty:
        frame.index = pd.DatetimeIndex([], tz=timezone_name, name=index_name)
    else:
        frame.index = pd.DatetimeIndex(
            pd.to_datetime(frame.index, utc=True).tz_convert(timezone_name),
            name=index_name,
        )
    return frame


def _restore_timestamp_timezone(frame, timezone_name):
    if "timestamp" in frame and not frame.empty:
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True
        ).dt.tz_convert(timezone_name)
    return frame


def _request(path, method="GET", payload=None, timeout=REQUEST_TIMEOUT, binary=False):
    data = None
    headers = {"Accept": "application/zip" if binary else "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(f"{BACKEND_URL}{path}", data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except (json.JSONDecodeError, AttributeError):
            pass
        error = OSError if exc.code >= 500 else ValueError
        raise error(f"Backend returned {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise OSError(f"Cannot reach the Forecast Studio backend at {BACKEND_URL}: {exc}") from exc

    return body if binary else json.loads(body.decode("utf-8"))


def list_jobs():
    return _request("/api/jobs")


def get_config():
    return _request("/api/config")


def inspect_data(frame, time_column, timezone, date_format):
    return _request(
        "/api/inspection",
        method="POST",
        payload={
            "data": _records(frame),
            "time_column": time_column,
            "timezone": timezone,
            "date_format": date_format,
        },
    )


def load_job(job_id):
    response = _request(f"/api/jobs/{quote(job_id, safe='')}")
    timezone_name = response.get("meta", {}).get("config", {}).get("timezone", "UTC")
    response["tables"] = {
        name: _split_frame(table)
        for name, table in response["tables"].items()
    }
    for name in ("history", "prepared", "quality"):
        response["tables"][name] = _restore_index_timezone(
            response["tables"][name], timezone_name
        )
    for name in ("test", "future"):
        response["tables"][name] = _restore_timestamp_timezone(
            response["tables"][name], timezone_name
        )
    closed = pd.read_json(io.StringIO(response["closed"]), orient="split")
    response["closed"] = _restore_index_timezone(closed, timezone_name).index
    return response


def delete_job(job_id):
    _request(f"/api/jobs/{quote(job_id, safe='')}", method="DELETE")


def download_job_archive(job_id):
    return _request(
        f"/api/jobs/{quote(job_id, safe='')}/archive",
        binary=True,
    )


def find_setup(filename, columns=None):
    query = {"filename": filename}
    if columns is not None:
        query["columns"] = json.dumps(list(columns), ensure_ascii=False)
    return _request(f"/api/setups?{urlencode(query)}")


def save_setup(filename, columns, values):
    return _request(
        "/api/setups",
        method="POST",
        payload={"filename": filename, "columns": list(columns), "values": values},
    )


def delete_setup(filename):
    _request(f"/api/setups?{urlencode({'filename': filename})}", method="DELETE")


def _records(frame):
    if frame.index.name is None:
        return json.loads(frame.to_json(orient="records", date_format="iso"))
    return json.loads(
        frame.reset_index().to_json(orient="records", date_format="iso")
    )


def _split_frame(value):
    return pd.read_json(io.StringIO(value), orient="split")


def prepare_history(
    *,
    frame,
    time_column,
    targets,
    date_format,
    timezone,
    frequency,
    calendar,
    settings,
):
    response = _request(
        "/api/preparations",
        method="POST",
        timeout=REQUEST_TIMEOUT,
        payload={
            "data": _records(frame),
            "time_column": time_column,
            "targets": list(targets),
            "date_format": date_format,
            "timezone": timezone,
            "frequency": frequency,
            "calendar": calendar,
            "settings": settings,
        },
    )
    prepared = {
        name: _split_frame(response[name])
        for name in ("history", "prepared", "quality", "summary", "zero_days")
    }
    for name in ("history", "prepared", "quality"):
        prepared[name] = _restore_index_timezone(prepared[name], timezone)
    if not prepared["zero_days"].empty:
        prepared["zero_days"]["date"] = pd.to_datetime(
            prepared["zero_days"]["date"]
        ).dt.date
    prepared["closed_rows"] = response["closed_rows"]
    prepared["closed_holidays"] = response["closed_holidays"]
    return prepared


def run_forecast(
    *,
    filename,
    signature,
    history,
    settings,
    prepared,
    quality,
    frequency,
    horizon,
    configuration,
):
    response = _request(
        "/api/forecasts",
        method="POST",
        timeout=FORECAST_TIMEOUT,
        payload={
            "filename": filename,
            "signature": signature,
            "history": _records(history),
            "prepared": _records(prepared),
            "quality": _records(quality),
            "settings": settings,
            "frequency": frequency,
            "horizon": int(horizon),
            "configuration": configuration,
        },
    )
    result = {
        name: _split_frame(frame)
        for name, frame in response["result"].items()
        if name not in ("archive", "closed")
    }
    for name in ("test", "future", "model_contexts"):
        result[name] = _restore_timestamp_timezone(
            result[name], configuration["timezone"]
        )
    result["archive"] = base64.b64decode(response["result"]["archive"])
    result["closed"] = pd.DatetimeIndex(
        pd.to_datetime(response["result"]["closed"], utc=True).tz_convert(
            configuration["timezone"]
        ),
        name="timestamp",
    )
    result["signature"] = response["signature"]
    return result, response.get("job_save_error")
