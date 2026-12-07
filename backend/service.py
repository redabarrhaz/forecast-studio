import base64
import importlib.metadata
import io
import json
import os
import zipfile
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd

from backend.core import (
    Calendar,
    FREQUENCIES,
    build_history,
    closed_slots,
    fill_context,
    future_index,
    local_dates,
    open_mask,
    parse_timestamps,
    schedule_mask,
    suggest_frequency,
    unexplained_zero_days,
    day_types as calendar_day_types,
)
from backend.forecasting import (
    MAX_FORECAST_HORIZON,
    SELECTION_VERSION,
    add_closed_slots,
    holdout_split,
    run_forecasting,
)
from backend.jobs import save_job
from backend.metrics import evaluate
from backend.model import LocalTimesFM


JOBS_DIR = os.environ.get("JOBS_DIR", "/app/data/jobs")
MODEL_PATH = os.environ.get("TIMESFM_MODEL_PATH", "/models/google--timesfm-3.0-pytorch")
DEVICE = os.environ.get("TIMESFM_DEVICE", "cpu")
HOLDOUT_FRACTION = 0.8


@lru_cache(maxsize=1)
def load_model(path, device):
    return LocalTimesFM(path, device)


def version_report():
    result = {}
    for package in ("timesfm", "torch", "pandas", "streamlit", "holidays"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "unknown"
    return result


def app_config():
    return {
        "frequencies": FREQUENCIES,
        "max_forecast_horizon": MAX_FORECAST_HORIZON,
        "selection_version": SELECTION_VERSION,
        "holdout_fraction": HOLDOUT_FRACTION,
    }


def inspect_data(payload):
    frame = pd.DataFrame(payload.data)
    timestamps = parse_timestamps(
        frame[payload.time_column], payload.timezone, payload.date_format
    )
    try:
        inferred_frequency = suggest_frequency(timestamps)
    except ValueError:
        inferred_frequency = None
    return {
        "duplicate_count": int(timestamps.duplicated().sum()),
        "inferred_frequency": inferred_frequency,
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
    }


def _archive_run(tables, configuration):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, table in tables.items():
            archive.writestr(name, table.to_csv(index=False))
        archive.writestr(
            "run.json",
            json.dumps(
                configuration,
                indent=2,
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            ),
        )
    return buffer.getvalue()


def _scores(test, targets):
    scores = {}
    for target in targets:
        part = test.loc[test["target"].eq(target)]
        model = evaluate(part["actual"], part["prediction"])
        baseline = evaluate(part["actual"], part["baseline"])
        error = model["WAPE %"]
        baseline_error = baseline["WAPE %"]
        scores[target] = {
            "precision": max(0.0, 100.0 - error) if error is not None else None,
            "error": error,
            "mae": model["MAE"],
            "baseline_precision": (
                max(0.0, 100.0 - baseline_error)
                if baseline_error is not None else None
            ),
        }
    return scores


def _frame_payload(frame):
    return frame.to_json(orient="split", date_format="iso", default_handler=str)


def prepare_history(payload):
    frame = pd.DataFrame(payload.data)
    if not payload.targets:
        raise ValueError("Select at least one numeric target column.")
    if not payload.calendar["weekdays"]:
        raise ValueError("Invalid operating schedule: select at least one weekday.")
    if payload.calendar["close_hour"] <= payload.calendar["open_hour"]:
        raise ValueError(
            "Invalid operating schedule: the closing hour must be after the opening hour."
        )
    if payload.calendar["close_holidays"] and not payload.calendar["country"]:
        raise ValueError("Give a holiday country code to close on public holidays.")
    if payload.frequency == "1D" and (
        payload.calendar["open_hour"] != 0
        or payload.calendar["close_hour"] != 24
    ):
        raise ValueError("Daily data (1D) needs full-day hours (0 to 24).")

    timestamps = parse_timestamps(
        frame[payload.time_column], payload.timezone, payload.date_format
    )
    if timestamps.duplicated().any():
        raise ValueError("Resolve duplicate timestamps upstream before preparing.")

    calendar = Calendar(**payload.calendar)
    history, quality = build_history(
        frame, timestamps, payload.targets, payload.frequency, calendar
    )
    closed = quality["closed"].to_numpy(dtype=bool)
    prepared = pd.DataFrame(index=history.index)
    prepared.index.name = "timestamp"
    summary_rows = []
    for target in payload.targets:
        observed = history[target]
        options = payload.settings[target]
        if options["nonnegative"] and observed.dropna().lt(0).any():
            raise ValueError(
                f"{target}: negative observations conflict with a count or nonnegative type."
            )
        source = observed.where(~closed, 0.0) if options["nonnegative"] else observed
        prepared[target] = fill_context(source, options["policy"])
        filled = observed.isna() & prepared[target].notna() & ~closed
        missing = int((observed.isna() & ~closed).sum())
        quality[f"{target}__imputed"] = filled
        quality[f"{target}__prepared_value"] = prepared[target]
        summary_rows.append(
            {
                "target": target,
                "expected_slots": len(history),
                "observed_values": int(observed.notna().sum()),
                "missing_values": missing,
                "filled_values": int(filled.sum()),
            }
        )

    nonnegative_targets = [
        target
        for target in payload.targets
        if payload.settings[target]["nonnegative"]
    ]
    zero_days = unexplained_zero_days(history, quality, nonnegative_targets)
    if not zero_days.empty:
        busy = set(
            local_dates(
                history.index[
                    history[payload.targets].fillna(0).ne(0).any(axis=1)
                ]
            ).date
        )
        zero_days = zero_days.loc[~zero_days["date"].isin(busy)].reset_index(drop=True)

    cutoff = holdout_split(len(history), HOLDOUT_FRACTION)
    return {
        "history": _frame_payload(history),
        "prepared": _frame_payload(prepared),
        "quality": _frame_payload(quality),
        "summary": _frame_payload(pd.DataFrame(summary_rows)),
        "zero_days": _frame_payload(zero_days),
        "closed_rows": int((~schedule_mask(timestamps, calendar)).sum()),
        "closed_holidays": int(closed.sum()),
        "cutoff": cutoff,
        "test_length": len(history) - cutoff,
        "natural_test": len(history) - int(len(history) * HOLDOUT_FRACTION),
    }


def _indexed_frame(rows, timezone_name):
    frame = pd.DataFrame(rows)
    if "timestamp" not in frame:
        raise ValueError("Forecast data must include timestamps.")
    stamps = pd.to_datetime(frame.pop("timestamp"), utc=True).dt.tz_convert(timezone_name)
    frame.index = pd.DatetimeIndex(stamps, name="timestamp")
    return frame


def run_forecast(payload):
    if not 1 <= payload.horizon <= MAX_FORECAST_HORIZON:
        raise ValueError(f"Future horizon must be between 1 and {MAX_FORECAST_HORIZON}.")

    history = _indexed_frame(payload.history, payload.configuration["timezone"])
    prepared = _indexed_frame(payload.prepared, payload.configuration["timezone"])
    quality = _indexed_frame(payload.quality, payload.configuration["timezone"])
    calendar = Calendar(**payload.configuration["calendar"])
    future_dates = future_index(
        history.index[-1], payload.frequency, payload.horizon, calendar
    )
    closed = quality["closed"].to_numpy(dtype=bool)
    future_closed = ~open_mask(future_dates, calendar)
    use_holiday_effects = payload.configuration.get("holiday_effects", False)
    history_day_types = (
        calendar_day_types(history.index, calendar) if use_holiday_effects else None
    )
    future_day_types = (
        calendar_day_types(future_dates, calendar) if use_holiday_effects else None
    )

    model = load_model(MODEL_PATH, DEVICE)
    result = run_forecasting(
        history=history,
        model=model,
        settings=payload.settings,
        horizon=payload.horizon,
        fraction=payload.configuration["context_fraction"],
        closed=closed,
        future_closed=future_closed,
        day_types=history_day_types,
        future_day_types=future_day_types,
    )
    result["future"]["timestamp"] = result["future"]["step"].map(
        dict(enumerate(future_dates, start=1))
    )

    closed_history = closed_slots(
        history.index[0], history.index[-1], payload.frequency, calendar
    )
    holdout_start = history.index[result["cutoff"]]
    result["test"] = add_closed_slots(
        result["test"],
        closed_history[closed_history >= holdout_start],
        payload.settings,
    )
    result["future"] = add_closed_slots(
        result["future"],
        closed_slots(history.index[-1], future_dates[-1], payload.frequency, calendar),
        payload.settings,
    )
    result["closed"] = closed_history

    configuration = {
        **payload.configuration,
        "selection_version": SELECTION_VERSION,
        "model_context_capacity": result["capacity"],
        "device": DEVICE,
        "versions": version_report(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    archive_tables = {
        "history_observed.csv": history.reset_index(),
        "history_prepared_preview.csv": prepared.reset_index(),
        "preparation_quality.csv": quality.reset_index(),
        "test_predictions.csv": result["test"],
        "future_predictions.csv": result["future"],
        "metrics.csv": result["metrics"],
        "context_selection_summary.csv": result["selection_summary"],
        "context_candidates.csv": result["selection_candidates"],
        "validation_folds.csv": result["validation_folds"],
        "actual_model_contexts.csv": result["model_contexts"],
        "holiday_effects.csv": result["day_effects"],
    }
    result["archive"] = _archive_run(archive_tables, configuration)

    target_names = list(payload.settings)
    meta = {
        "filename": payload.filename,
        "targets": target_names,
        "settings": payload.settings,
        "frequency": payload.frequency,
        "horizon": int(payload.horizon),
        "test_slots": len(history) - int(result["cutoff"]),
        "history_start": str(history.index[0]),
        "history_end": str(history.index[-1]),
        "cutoff": int(result["cutoff"]),
        "capacity": int(result["capacity"]),
        "scores": _scores(result["test"], target_names),
        "config": configuration,
    }
    stored = {
        "history": history,
        "prepared": prepared,
        "quality": quality,
        "closed": pd.DataFrame(
            {"closed": True},
            index=pd.DatetimeIndex(closed_history, name="timestamp"),
        ),
        **{
            name: result[name]
            for name in (
                "test",
                "future",
                "metrics",
                "selection_summary",
                "selection_candidates",
                "validation_folds",
                "day_effects",
            )
        },
    }
    try:
        save_job(JOBS_DIR, stored, meta)
        job_save_error = None
    except (OSError, ValueError, TypeError) as exc:
        job_save_error = str(exc)

    frames = {
        name: _frame_payload(result[name])
        for name in (
            "test",
            "future",
            "metrics",
            "selection_summary",
            "selection_candidates",
            "validation_folds",
            "model_contexts",
            "day_effects",
        )
    }
    frames["closed"] = [stamp.isoformat() for stamp in closed_history]
    frames["archive"] = base64.b64encode(result["archive"]).decode("ascii")
    return {
        "signature": payload.signature,
        "result": frames,
        "job_save_error": job_save_error,
    }
