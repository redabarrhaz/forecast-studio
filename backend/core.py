from dataclasses import dataclass
from io import BytesIO

import holidays
import numpy as np
import pandas as pd


MAX_GRID_POINTS = 200_000
FREQUENCIES = ["1min", "5min", "15min", "30min", "1h", "1D"]


@dataclass(frozen=True)
class Calendar:
    weekdays: tuple = (0, 1, 2, 3, 4, 5, 6)
    open_hour: float = 0.0
    close_hour: float = 24.0
    country: str = ""
    subdivision: str = ""
    close_holidays: bool = False
    closed_dates: tuple = ()  # extra closed days, "YYYY-MM-DD" (outages, local closures)


DAY_TYPES = {
    "holiday": "Public holiday (open)",
    "bridge": "Bridge day",
    "after_holiday": "Day after a holiday",
    "before_holiday": "Day before a holiday",
}


def read_upload(content, filename, encoding="utf-8-sig", sheet=0):
    stream = BytesIO(content)
    suffix = filename.lower().rsplit(".", 1)[-1]

    if suffix == "csv":
        return pd.read_csv(
            stream, sep=None, engine="python", encoding=encoding
        )
    if suffix == "xlsx":
        return pd.read_excel(stream, sheet_name=sheet)
    if suffix == "parquet":
        return pd.read_parquet(stream)

    raise ValueError("Supported formats: CSV, XLSX, Parquet.")


def suggest_time_column(df):
    hints = ("timestamp", "datetime", "date", "début", "debut", "start")
    candidates = [
        c for c in df.columns
        if any(h in str(c).lower() for h in hints)
    ]
    return candidates[0] if candidates else df.columns[0]


def numeric_candidates(df, excluded=()):
    result = []
    for column in df.columns:
        if column in excluded:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        if values.notna().mean() >= 0.5 and values.nunique() > 1:
            result.append(column)
    return result


def parse_timestamps(values, timezone, date_format=""):
    parsed = pd.to_datetime(
        values,
        format=date_format or "mixed",
        errors="raise",
    )
    index = pd.DatetimeIndex(parsed)

    if index.hasnans:
        raise ValueError("Timestamp column contains empty dates.")

    if index.tz is None:
        # Ambiguous/nonexistent daylight-saving times require correction.
        index = index.tz_localize(
            timezone, ambiguous="raise", nonexistent="raise"
        )
    else:
        index = index.tz_convert(timezone)

    return index


def suggest_frequency(index):
    differences = index.sort_values().unique().to_series().diff().dropna()
    if differences.empty:
        raise ValueError("At least two distinct timestamps are required.")

    step = differences.mode().iloc[0]
    for frequency in FREQUENCIES:
        if step == pd.Timedelta(frequency):
            return frequency

    raise ValueError(
        f"Suggested interval is {step}. "
        "This starter supports minute/hour intervals and daily data."
    )


def holiday_names(index, calendar):
    if not calendar.country:
        return [""] * len(index)

    provider = holidays.country_holidays(
        calendar.country,
        subdiv=calendar.subdivision or None,
        years=sorted(set(index.year)),
    )
    return [provider.get(t.date(), "") for t in index]


def schedule_mask(index, calendar):
    """Open weekdays and hours: closures that repeat every week.

    These slots are removed from the model timeline without breaking the
    weekly cycle. Holidays are irregular, so they stay on the timeline as
    closed slots (see open_mask).
    """
    hour = index.hour + index.minute / 60
    return (
        np.isin(index.dayofweek, calendar.weekdays)
        & (hour >= calendar.open_hour)
        & (hour < calendar.close_hour)
    )


def local_dates(index):
    """Wall-clock calendar days of a timestamp index, as a naive normalized index."""
    index = pd.DatetimeIndex(index)
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def open_mask(index, calendar):
    mask = schedule_mask(index, calendar)
    if calendar.close_holidays:
        mask &= np.array(
            [not name for name in holiday_names(index, calendar)]
        )
    if calendar.closed_dates:
        mask &= ~np.isin(local_dates(index).strftime("%Y-%m-%d"), list(calendar.closed_dates))
    return mask


def day_types(index, calendar):
    """Label each slot with its position relative to public holidays (see DAY_TYPES).

    Only holidays falling Monday to Friday count. Weekends, holidays and closed
    weekdays are days off; a working day between two days off next to a holiday
    is a bridge day. Open holidays are labelled only when they are not closed.
    """
    labels = np.full(len(index), "", dtype=object)
    if not calendar.country or not len(index):
        return labels

    dates = local_dates(index)
    days = pd.date_range(dates.min() - pd.Timedelta(days=10), dates.max() + pd.Timedelta(days=10), freq="D")
    weekday = days.dayofweek < 5
    holiday = weekday & np.array([bool(name) for name in holiday_names(days, calendar)])
    work = weekday & np.isin(days.dayofweek, calendar.weekdays) & ~holiday

    kinds = np.full(len(days), "", dtype=object)
    if not calendar.close_holidays:
        kinds[holiday & np.isin(days.dayofweek, calendar.weekdays)] = "holiday"
    for i in np.flatnonzero(work):
        j, holiday_before = i - 1, False
        while j >= 0 and not work[j]:
            holiday_before |= holiday[j]
            j -= 1
        k, holiday_after = i + 1, False
        while k < len(days) and not work[k]:
            holiday_after |= holiday[k]
            k += 1
        if j < i - 1 and k > i + 1 and (holiday_before or holiday_after):
            kinds[i] = "bridge"
        elif holiday_before:
            kinds[i] = "after_holiday"
        elif holiday_after:
            kinds[i] = "before_holiday"

    return kinds[days.get_indexer(dates)]


def unexplained_zero_days(history, quality, targets, window_days=28):
    """Open days where every target is 0 although the same weekday usually has activity.

    These are often outages, local closures or regional holidays. Left as they are,
    the model learns them as real low demand.
    """
    columns = ["date", "weekday", "holiday", "usual_total"]
    if not targets:
        return pd.DataFrame(columns=columns)

    dates = local_dates(history.index)
    values = history[list(targets)]
    daily = pd.DataFrame({
        "total": values.abs().sum(axis=1, min_count=1).groupby(dates).sum(min_count=1),
        "observed": values.notna().any(axis=1).groupby(dates).sum(),
        "holiday": quality["holiday"].groupby(dates).first() if "holiday" in quality else "",
    })
    daily = daily.loc[daily["observed"] > 0]

    rows = []
    for day in daily.index[daily["total"].eq(0)]:
        near = (daily.index.dayofweek == day.dayofweek) & (np.abs((daily.index - day).days) <= window_days)
        references = daily.loc[near & (daily.index != day), "total"]
        if len(references) >= 2 and references.median() > 0:
            rows.append({
                "date": day.date(),
                "weekday": day.strftime("%a"),
                "holiday": daily.at[day, "holiday"] or "",
                "usual_total": float(references.median()),
            })
    return pd.DataFrame(rows, columns=columns)


def regular_grid(start, end, frequency):
    step = pd.Timedelta(frequency)
    if step <= pd.Timedelta(0):
        raise ValueError("Frequency must be positive.")

    estimated = int((end - start) / step) + 2
    if estimated > MAX_GRID_POINTS:
        raise ValueError(
            "Requested calendar is too large for this starter. "
            "Reduce the historical range."
        )

    return pd.date_range(start, end, freq=frequency)


def build_history(df, timestamps, targets, frequency, calendar):
    if timestamps.duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected. Select a single entity "
            "or resolve duplicate rows before forecasting."
        )

    values = {}
    for target in targets:
        original = df[target]
        parsed = pd.to_numeric(original, errors="coerce")
        nonempty = original.notna() & original.astype(str).str.strip().ne("")
        if (nonempty & parsed.isna()).any():
            raise ValueError(f"{target}: nonnumeric values need correction.")
        if np.isinf(parsed.to_numpy(dtype=float)).any():
            raise ValueError(f"{target}: infinite values are unsupported.")
        values[target] = parsed.to_numpy(dtype=float)

    history = pd.DataFrame(values, index=timestamps).sort_index()
    grid = regular_grid(history.index.min(), history.index.max(), frequency)

    if not history.index.isin(grid).all():
        raise ValueError(
            "Some timestamps do not align with the selected frequency. "
            "This version does not aggregate or round timestamps."
        )

    closed = ~open_mask(history.index, calendar)
    if closed.any():
        # Rows on closed days or hours are accepted only when they carry no activity.
        if history.loc[closed].fillna(0).ne(0).to_numpy().any():
            raise ValueError(
                "Some rows with nonzero values fall outside the selected operating calendar. "
                "Correct the schedule or filter those rows explicitly."
            )
        # Closed slots are not observations: they are never scored.
        history.loc[closed] = np.nan
    history = history.loc[schedule_mask(history.index, calendar)]
    if history.empty:
        raise ValueError("Every row falls on a closed day or hour.")

    grid = regular_grid(history.index.min(), history.index.max(), frequency)
    grid = grid[schedule_mask(grid, calendar)]
    if not len(grid):
        raise ValueError("The configured calendar has no operating slots.")

    prepared = history.reindex(grid)
    prepared.index.name = "timestamp"

    quality = pd.DataFrame(index=grid)
    quality.index.name = "timestamp"
    quality["row_present"] = grid.isin(history.index)
    quality["holiday"] = holiday_names(grid, calendar)
    quality["closed"] = ~open_mask(grid, calendar)

    for target in targets:
        quality[f"{target}__observed"] = prepared[target].notna()

    return prepared, quality


def future_index(last_timestamp, frequency, horizon, calendar):
    # Generate bounded chunks and keep the original timestamp alignment.
    start = last_timestamp
    selected = []
    count = 0

    for _ in range(120):
        end = start + pd.DateOffset(days=31)
        chunk = regular_grid(start, end, frequency)
        chunk = chunk[chunk > start]

        if not len(chunk):
            raise ValueError("Could not construct future timestamps.")

        start = chunk[-1]
        chunk = chunk[schedule_mask(chunk, calendar)]
        selected.extend(chunk)
        count += len(chunk)

        if count >= horizon:
            return pd.DatetimeIndex(selected[:horizon], name="timestamp")

    raise ValueError("No sufficient operating slots within the search limit.")


def closed_slots(start, end, frequency, calendar):
    """Grid slots between start and end (inclusive) outside the weekly schedule."""
    grid = regular_grid(start, end, frequency)
    return grid[~schedule_mask(grid, calendar)]


def fill_context(series, policy):
    """Call only with history available at the forecasting cutoff."""
    if series.notna().sum() < 2:
        raise ValueError(f"{series.name}: too few observed context values.")

    if policy == "reject":
        result = series.copy()
    elif policy == "ffill":
        result = series.ffill(limit=3)
    elif policy == "median":
        result = series.fillna(series.median())
    elif policy == "zero":
        result = series.fillna(0)
    else:
        raise ValueError(f"Unknown filling policy: {policy}")

    if result.isna().any():
        raise ValueError(
            f"{series.name}: unresolved gaps under '{policy}'. "
            "Choose another policy or repair the input."
        )
    return result


def chronological_split(length, fraction=0.8):
    cutoff = int(length * fraction)
    if cutoff < 16 or length - cutoff < 2:
        raise ValueError(
            "Need at least 16 context slots and 2 evaluation slots."
        )
    return cutoff


def evaluate(actual, prediction):
    """Direct forecast evaluation. No tolerance parameter or hit-rate metric."""
    import numpy as np

    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    if actual.ndim != 1 or prediction.ndim != 1:
        raise ValueError("Actual and prediction must be one-dimensional.")

    if actual.shape != prediction.shape:
        raise ValueError("Actual and prediction must have matching lengths.")

    valid = np.isfinite(actual) & np.isfinite(prediction)
    actual = actual[valid]
    prediction = prediction[valid]

    if actual.size == 0:
        return {
            "observations": 0,
            "MAE": None,
            "RMSE": None,
            "WAPE %": None,
            "Bias": None,
        }

    difference = prediction - actual
    absolute_error = np.abs(difference)
    volume = float(np.abs(actual).sum())

    return {
        "observations": int(actual.size),
        "MAE": float(absolute_error.mean()),
        "RMSE": float(np.sqrt(np.mean(difference ** 2))),
        "WAPE %": (
            float(100.0 * absolute_error.sum() / volume)
            if volume > 0
            else None
        ),
        "Bias": float(difference.mean()),
    }