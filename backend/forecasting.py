from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.core import DAY_TYPES, chronological_split, evaluate, fill_context, local_dates

SELECTION_VERSION = "automatic-context-v4-no-tolerance-fixed"
MIN_CONTEXT = 16
MAX_VALIDATION_FOLDS = 3
MIN_VALIDATION_FOLDS = 2
MIN_VALIDATION_COVERAGE = 0.5
TIE_RELATIVE_TOLERANCE = 0.001
MAX_FORECAST_HORIZON = 2048
EFFECT_WINDOW_DAYS = 28
MIN_EFFECT_EVENTS = 2
MAX_EFFECT_FACTOR = 3.0


@dataclass(frozen=True)
class ContextPolicy:
    name: str
    slots: int | None

    def effective_slots(self, available, capacity):
        if self.slots is None:
            return min(available, capacity)
        return min(self.slots, available, capacity)


@dataclass
class SelectionResult:
    policy: ContextPolicy
    status: str
    reason: str
    candidates: pd.DataFrame
    folds: pd.DataFrame


def model_context_capacity(model):
    capacity = getattr(model, "max_context", None)
    if capacity is None:
        underlying = getattr(model, "engine", None)
        capacity = getattr(underlying, "global_context", None)
    if capacity is None:
        raise ValueError("Cannot determine model context capacity.")
    capacity = int(capacity)
    if capacity < MIN_CONTEXT:
        raise ValueError("Model context capacity is too small.")
    return capacity


def prepare_context(series, policy, capacity, filling_policy):
    size = policy.effective_slots(len(series), capacity)
    if size < MIN_CONTEXT:
        raise ValueError(f"At least {MIN_CONTEXT} historical slots are required.")
    raw_window = series.iloc[-size:].copy()
    filled = fill_context(raw_window, filling_policy)
    values = filled.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Prepared model context is not finite.")
    return filled


def candidate_policies(earliest_context, capacity):
    longest = min(earliest_context, capacity)
    lengths = {
        max(MIN_CONTEXT, longest // 8),
        max(MIN_CONTEXT, longest // 4),
        max(MIN_CONTEXT, longest // 2),
        longest,
    }
    policies = [
        ContextPolicy(f"last_{n}", n)
        for n in sorted(lengths)
        if MIN_CONTEXT <= n <= longest
    ]
    policies.append(ContextPolicy("all_available", None))
    return policies


def validation_folds(series, horizon):
    if horizon < 1:
        raise ValueError("Validation horizon must be positive.")

    columns = [
        "fold",
        "cutoff_position",
        "stop_position_exclusive",
        "context_end",
        "validation_start",
        "validation_end",
        "observed_values",
        "observed_fraction",
        "used",
    ]

    possible = (len(series) - MIN_CONTEXT) // horizon
    count = min(MAX_VALIDATION_FOLDS, max(0, possible))
    rows = []

    for fold_number in range(count):
        cutoff = len(series) - (count - fold_number) * horizon
        stop = cutoff + horizon
        actual = series.iloc[cutoff:stop].to_numpy(dtype=float)

        observed = int(np.isfinite(actual).sum())
        coverage = observed / horizon
        usable = (
            observed >= 2
            and coverage >= MIN_VALIDATION_COVERAGE
        )

        rows.append({
            "fold": fold_number + 1,
            "cutoff_position": cutoff,
            "stop_position_exclusive": stop,
            "context_end": str(series.index[cutoff - 1]),
            "validation_start": str(series.index[cutoff]),
            "validation_end": str(series.index[stop - 1]),
            "observed_values": observed,
            "observed_fraction": coverage,
            "used": usable,
        })

    result = pd.DataFrame(rows, columns=columns)

    # Keep a boolean mask even when the table has no rows.
    result["used"] = result["used"].astype(bool)

    return result


def checked_prediction(model, context, horizon, nonnegative):
    context_values = context.to_numpy(dtype=float) if hasattr(context, "to_numpy") else np.asarray(context, dtype=float)
    point, low, high = model.predict(context_values, int(horizon), nonnegative)
    arrays = [np.asarray(v, dtype=float).reshape(-1).copy() for v in (point, low, high)]

    if any(a.shape != (horizon,) for a in arrays):
        raise ValueError("Model returned unexpected forecast shape.")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Model returned nonfinite predictions.")
    if (arrays[1] > arrays[2]).any():
        raise ValueError("Model returned inverted uncertainty bounds.")

    if nonnegative:
        arrays = [np.maximum(a, 0.0) for a in arrays]

    return tuple(arrays)


def select_context(series, model, capacity, horizon, filling_policy, nonnegative=False, notify=None, closed=None):
    if isinstance(filling_policy, list) and len(series) < 32:
        return SelectionResult(
            ContextPolicy("all_available", None),
            "fallback",
            "Fewer than 2 usable validation folds",
            pd.DataFrame(),
            validation_folds(series, horizon),
        )
    if not 1 <= horizon <= MAX_FORECAST_HORIZON:
        raise ValueError("Unsupported forecast horizon.")
    closed = np.zeros(len(series), dtype=bool) if closed is None else np.asarray(closed, dtype=bool)

    folds = validation_folds(series, horizon)
    usable = folds.loc[folds["used"].astype(bool)].copy()

    if len(usable) < MIN_VALIDATION_FOLDS:
        policy = ContextPolicy("all_available", None)
        context = prepare_context(series, policy, capacity, filling_policy)

        candidates = pd.DataFrame(
            [
                {
                    "policy": policy.name,
                    "context_slots": None,
                    "effective_slots_latest": len(context),
                    "validation_MAE": None,
                    "complete": False,
                    "selected": True,
                    "reason": "Insufficient usable validation folds",
                }
            ]
        )
        return SelectionResult(
            policy=policy,
            status="fallback",
            reason="Insufficient usable validation folds.",
            candidates=candidates,
            folds=folds,
        )

    earliest = int(usable["cutoff_position"].min())
    policies = candidate_policies(earliest, capacity)
    records = []

    for policy in policies:
        errors = []
        failure = ""

        for fold in usable.to_dict("records"):
            cutoff = int(fold["cutoff_position"])
            stop = int(fold["stop_position_exclusive"])

            if notify:
                notify(f"Testing {policy.name} · fold {fold['fold']}")

            try:
                context = prepare_context(series.iloc[:cutoff], policy, capacity, filling_policy)
            except ValueError as exc:
                failure = str(exc)
                break

            pred, _, _ = checked_prediction(model, context, horizon, nonnegative)
            actual = series.iloc[cutoff:stop].to_numpy(dtype=float)
            observed = np.isfinite(actual) & ~closed[cutoff:stop]
            errors.extend(np.abs(pred[observed] - actual[observed]).tolist())

        if not failure:
            try:
                prepare_context(series, policy, capacity, filling_policy)
            except ValueError as exc:
                failure = str(exc)

        complete = not failure and bool(errors)
        records.append(
            {
                "policy": policy.name,
                "context_slots": policy.slots,
                "effective_slots_latest": policy.effective_slots(len(series), capacity),
                "validation_MAE": float(np.mean(errors)) if complete else None,
                "complete": complete,
                "selected": False,
                "reason": failure,
            }
        )

    table = pd.DataFrame(records)
    eligible = table.loc[table["complete"]].copy()
    if eligible.empty:
        raise ValueError("No context candidate can be evaluated.")

    best = float(eligible["validation_MAE"].min())
    tol = max(1e-12, abs(best) * TIE_RELATIVE_TOLERANCE)
    tied = eligible.loc[eligible["validation_MAE"] <= best + tol].copy()
    tied["expanding_priority"] = tied["policy"].eq("all_available").astype(int)
    tied = tied.sort_values(["effective_slots_latest", "expanding_priority", "policy"])

    selected_name = tied.iloc[0]["policy"]
    policy = next(p for p in policies if p.name == selected_name)
    table.loc[table["policy"].eq(selected_name), "selected"] = True

    return SelectionResult(
        policy=policy,
        status="validated",
        reason="Selected by validation MAE.",
        candidates=table,
        folds=folds,
    )


def estimate_day_effects(series, kinds):
    """Learn how much each holiday day type moves the daily volume.

    Each labelled day is compared with the median of the same weekday on normal
    days within EFFECT_WINDOW_DAYS. The factor is the median ratio, shrunk toward
    1 when few events were seen (weight n / (n + 2)), clipped to [0, 3]. Day types
    with fewer than MIN_EFFECT_EVENTS events get no factor. Only `series` is
    read, so pass training data only when the result will be scored.
    """
    values = series.to_numpy(dtype=float)
    frame = pd.DataFrame(
        {"value": values, "observed": np.isfinite(values), "kind": np.asarray(kinds, dtype=object)},
        index=local_dates(series.index),
    )
    grouped = frame.groupby(level=0)
    daily = pd.DataFrame({
        "total": grouped["value"].mean() * grouped["value"].size(),
        "coverage": grouped["observed"].mean(),
        "kind": grouped["kind"].first(),
    })
    daily = daily.loc[daily["coverage"] >= 0.8]
    normal = daily.loc[daily["kind"].eq(""), "total"]

    rows = []
    for kind in DAY_TYPES:
        ratios = []
        for day in daily.index[daily["kind"].eq(kind)]:
            near = (normal.index.dayofweek == day.dayofweek) & (np.abs((normal.index - day).days) <= EFFECT_WINDOW_DAYS)
            usual = normal.loc[near]
            if len(usual) >= 2 and usual.median() > 0:
                ratios.append(float(daily.at[day, "total"]) / float(usual.median()))
        factor = np.nan
        if len(ratios) >= MIN_EFFECT_EVENTS:
            weight = len(ratios) / (len(ratios) + 2)
            factor = float(np.clip(1 + weight * (np.median(ratios) - 1), 0, MAX_EFFECT_FACTOR))
        rows.append({"day_type": kind, "events": len(ratios), "factor": factor})
    return pd.DataFrame(rows, columns=["day_type", "events", "factor"])


def day_factors(kinds, effects):
    lookup = {row.day_type: row.factor for row in effects.itertuples() if np.isfinite(row.factor)}
    return np.array([lookup.get(kind, 1.0) for kind in kinds], dtype=float)


def add_closed_slots(frame, closed, settings):
    """Insert closed-calendar slots into a per-target prediction table.

    The operation is closed there, so count and nonnegative targets are forecast
    at 0 and continuous targets stay empty. Closed rows have no actual, so they
    are never scored.
    """
    frame = frame if "closed" in frame else frame.assign(closed=False)
    if len(closed):
        parts = [frame]
        for target, options in settings.items():
            value = 0.0 if options["nonnegative"] else np.nan
            rows = pd.DataFrame({"timestamp": closed, "target": target, "closed": True})
            for column in ("prediction", "q10", "q90", "baseline", "unadjusted"):
                if column in frame.columns:
                    rows[column] = value
            if "adjustment" in frame.columns:
                rows["adjustment"] = 1.0
            if "day_type" in frame.columns:
                rows["day_type"] = ""
            parts.append(rows)
        frame = pd.concat(parts, ignore_index=True)
        frame = frame.sort_values(["target", "timestamp"], kind="stable").reset_index(drop=True)
    if "step" in frame.columns:
        frame["step"] = frame["step"].astype("Int64")
    return frame


def holdout_split(length, fraction=0.8):
    """Chronological cutoff whose holdout fits one model call.

    The holdout is the latest (1 - fraction) share of the history, capped at
    MAX_FORECAST_HORIZON slots so long histories are scored on their most
    recent 2048 slots instead of failing.
    """
    cutoff = chronological_split(length, fraction)
    return max(cutoff, length - MAX_FORECAST_HORIZON)


def run_forecasting(
    history, model, settings, horizon, fraction=0.8, notify=None, closed=None, future_closed=None,
    day_types=None, future_day_types=None,
):
    """closed / future_closed: boolean masks of slots the calendar closes (public holidays).

    Those slots stay on the timeline so the weekly cycle keeps its length. The model
    sees them as 0 for count and nonnegative targets, their predictions are forced to
    0 (empty for continuous targets), and they are never scored.

    day_types / future_day_types: optional per-slot labels from core.day_types. When
    given, count and nonnegative forecasts are scaled by the day effects learned from
    history (the holdout only uses effects learned before the cutoff).
    """
    if history.empty:
        raise ValueError("History is empty.")
    if not history.index.is_monotonic_increasing:
        raise ValueError("History must be sorted.")
    if history.index.has_duplicates:
        raise ValueError("History must have unique timestamps.")
    if not 1 <= horizon <= MAX_FORECAST_HORIZON:
        raise ValueError("Future horizon must be between 1 and 2048.")

    capacity = model_context_capacity(model)
    cutoff = holdout_split(len(history), fraction)
    test_length = len(history) - cutoff
    closed = np.zeros(len(history), dtype=bool) if closed is None else np.asarray(closed, dtype=bool)
    future_closed = np.zeros(horizon, dtype=bool) if future_closed is None else np.asarray(future_closed, dtype=bool)
    if closed.shape != (len(history),) or future_closed.shape != (horizon,):
        raise ValueError("Closed-slot masks do not match the history or the horizon.")
    adjust = day_types is not None and future_day_types is not None
    day_types = np.full(len(history), "", dtype=object) if day_types is None else np.asarray(day_types, dtype=object)
    future_day_types = (
        np.full(horizon, "", dtype=object) if future_day_types is None else np.asarray(future_day_types, dtype=object)
    )
    if day_types.shape != (len(history),) or future_day_types.shape != (horizon,):
        raise ValueError("Day-type labels do not match the history or the horizon.")

    def close(arrays, mask, nonnegative):
        value = 0.0 if nonnegative else np.nan
        return [np.where(mask, value, a) for a in arrays]

    tests, futures, metrics = [], [], []
    summaries, selection_tables, fold_tables, context_tables, effect_tables = [], [], [], [], []

    for target, options in settings.items():
        raw = history[target].astype(float)
        if np.isinf(raw.to_numpy()).any():
            raise ValueError(f"{target}: infinite values are unsupported.")
        if options["nonnegative"] and raw.dropna().lt(0).any():
            raise ValueError(f"{target}: negative observations conflict with nonnegative mode.")
        # Model input: closed slots carry no activity for count and nonnegative targets.
        series = raw.where(~closed, 0.0) if options["nonnegative"] else raw.where(~closed)
        raw = raw.where(~closed)

        train = series.iloc[:cutoff]
        actual = raw.iloc[cutoff:]
        if not actual.notna().any():
            raise ValueError(f"{target}: no observed final-test values.")

        def target_notify(msg):
            if notify:
                notify(f"{target} · {msg}")

        selection = select_context(
            train,
            model,
            capacity,
            horizon,
            options["policy"],
            options["nonnegative"],
            target_notify,
            closed=closed[:cutoff],
        )

        test_context = prepare_context(train, selection.policy, capacity, options["policy"])
        target_notify("Evaluating final test")
        pred, q10, q90 = checked_prediction(model, test_context, test_length, options["nonnegative"])
        baseline = np.repeat(float(test_context.iloc[-1]), test_length)
        unadjusted = pred.copy()
        factor = np.ones(test_length)
        adjust_target = adjust and options["nonnegative"]
        if adjust_target:
            effects = estimate_day_effects(raw.iloc[:cutoff], day_types[:cutoff])
            effect_tables.append(effects.assign(target=target, stage="holdout"))
            factor = day_factors(day_types[cutoff:], effects)
            pred, q10, q90 = pred * factor, q10 * factor, q90 * factor
        pred, q10, q90, baseline, unadjusted = close(
            [pred, q10, q90, baseline, unadjusted], closed[cutoff:], options["nonnegative"]
        )

        test = pd.DataFrame(
            {
                "timestamp": actual.index,
                "target": target,
                "actual": actual.to_numpy(),
                "prediction": pred,
                "q10": q10,
                "q90": q90,
                "baseline": baseline,
                "closed": closed[cutoff:],
                "day_type": day_types[cutoff:],
                "adjustment": factor,
                "unadjusted": unadjusted,
            }
        )
        test["difference"] = test["prediction"] - test["actual"]
        test["absolute_error"] = test["difference"].abs()

        score = evaluate(actual, pred)
        score.update({"target": target, "model": "TimesFM"})
        metrics.append(score)

        base_score = evaluate(actual, baseline)
        base_score.update({"target": target, "model": "Last-value baseline"})
        metrics.append(base_score)

        future_context = prepare_context(series, selection.policy, capacity, options["policy"])
        target_notify("Generating future forecast")
        pred_f, q10_f, q90_f = checked_prediction(model, future_context, horizon, options["nonnegative"])
        factor_f = np.ones(horizon)
        if adjust_target:
            effects = estimate_day_effects(raw, day_types)
            effect_tables.append(effects.assign(target=target, stage="future"))
            factor_f = day_factors(future_day_types, effects)
            pred_f, q10_f, q90_f = pred_f * factor_f, q10_f * factor_f, q90_f * factor_f
        pred_f, q10_f, q90_f = close([pred_f, q10_f, q90_f], future_closed, options["nonnegative"])

        future = pd.DataFrame(
            {
                "step": np.arange(1, horizon + 1),
                "target": target,
                "prediction": pred_f,
                "q10": q10_f,
                "q90": q90_f,
                "closed": future_closed,
                "day_type": future_day_types,
                "adjustment": factor_f,
            }
        )

        for stage, context in [("final_test", test_context), ("future", future_context)]:
            context_tables.append(
                pd.DataFrame(
                    {
                        "timestamp": context.index,
                        "target": target,
                        "stage": stage,
                        "prepared_value": context.to_numpy(),
                    }
                )
            )

        selection_tables.append(selection.candidates.assign(target=target))
        fold_tables.append(selection.folds.assign(target=target))
        summaries.append(
            {
                "target": target,
                "selection_status": selection.status,
                "selected_policy": selection.policy.name,
                "selected_fixed_slots": selection.policy.slots,
                "test_context_slots": len(test_context),
                "future_context_slots": len(future_context),
                "model_capacity": capacity,
                "validation_horizon": horizon,
                "final_test_horizon": test_length,
                "reason": selection.reason,
            }
        )

        tests.append(test)
        futures.append(future)

    return {
        "test": pd.concat(tests, ignore_index=True),
        "future": pd.concat(futures, ignore_index=True),
        "metrics": pd.DataFrame(metrics),
        "selection_summary": pd.DataFrame(summaries),
        "selection_candidates": pd.concat(selection_tables, ignore_index=True),
        "validation_folds": pd.concat(fold_tables, ignore_index=True),
        "model_contexts": pd.concat(context_tables, ignore_index=True),
        "day_effects": (
            pd.concat(effect_tables, ignore_index=True)
            if effect_tables
            else pd.DataFrame(columns=["day_type", "events", "factor", "target", "stage"])
        ),
        "cutoff": cutoff,
        "capacity": capacity,
    }