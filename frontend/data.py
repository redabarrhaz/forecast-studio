import pandas as pd


def suggest_time_column(frame):
    hints = ("timestamp", "datetime", "date", "début", "debut", "start")
    candidates = [
        column
        for column in frame.columns
        if any(hint in str(column).lower() for hint in hints)
    ]
    return candidates[0] if candidates else frame.columns[0]


def numeric_candidates(frame, excluded=()):
    result = []
    for column in frame.columns:
        if column in excluded:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().mean() >= 0.5 and values.nunique() > 1:
            result.append(column)
    return result
