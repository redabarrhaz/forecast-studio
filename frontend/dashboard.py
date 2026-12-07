import html
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


DAY_TYPES = {
    "holiday": "Public holiday (open)",
    "bridge": "Bridge day",
    "after_holiday": "Day after a holiday",
    "before_holiday": "Day before a holiday",
}


def evaluate(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if actual.ndim != 1 or prediction.ndim != 1:
        raise ValueError("Actual and prediction must be one-dimensional.")
    if actual.shape != prediction.shape:
        raise ValueError("Actual and prediction must have matching lengths.")

    valid = np.isfinite(actual) & np.isfinite(prediction)
    actual = actual[valid]
    prediction = prediction[valid]
    if not actual.size:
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
            float(100.0 * absolute_error.sum() / volume) if volume > 0 else None
        ),
        "Bias": float(difference.mean()),
    }

# Taste Skill v2 app sheet: achromatic-ledger (seed 1309809692).
# The chrome is ink and grey; the one chart hue (#1d5fbf) marks the screen's
# main data element, the future forecast. The holdout comparison is grey.
INK = "#141414"
MUTED = "#6b6b6b"
GREY = "#8a8a8a"
LIGHT = "#c4c4c4"
HUE = "#1d5fbf"
WARNING = "#92400e"
GRID = "#ececec"
FONT = "Geist, Inter, system-ui, sans-serif"

COLOR_PREPARED = "#94a3b8"      # prepared history line (soft slate)
COLOR_ACTUAL = "#475569"        # observed actual dots (slate)
COLOR_TEST_PRED = "#0d9488"     # holdout prediction (teal)
COLOR_FUTURE = "#3b82f6"        # future forecast (sky blue)
COLOR_BASELINE = "#a78bfa"      # last-value baseline (lavender)
COLOR_FILLED = "#e11d48"        # imputed slots (rose)
COLOR_DIFF = "#f59e0b"          # difference line, |prediction - actual| (amber)
COLOR_BAND_TEST = "rgba(13, 148, 136, 0.14)"
COLOR_BAND_FUTURE = "rgba(59, 130, 246, 0.15)"
HOLDOUT_SHADE = "rgba(100, 116, 139, 0.06)"

# Slot partition colours, shared by the setup strip and the dashboard strip.
SEG_POOL = "#dcdcdc"
SEG_CONTEXT = INK
SEG_HOLDOUT = COLOR_TEST_PRED
SEG_FUTURE = COLOR_FUTURE

VIEW_OPTIONS = ["Recent", "Holdout check", "Forecast only", "Full history"]


def esc(value):
    return html.escape(str(value))


def fmt(value, decimals=2, signed=False):
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):{'+' if signed else ''},.{decimals}f}"


def pill(text, tone="neutral"):
    return f'<span class="fa-pill fa-pill--{tone}">{esc(text)}</span>'


def card_head(title, sub=None, meta=None):
    sub_html = f'<div class="fa-card-sub">{sub}</div>' if sub else ""
    meta_html = f'<div class="fa-card-meta">{meta}</div>' if meta else ""
    st.markdown(
        f'<div class="fa-card-head"><div><div class="fa-card-title">{esc(title)}</div>'
        f"{sub_html}</div>{meta_html}</div>",
        unsafe_allow_html=True,
    )


def render_kpi_strip(items):
    """Divided KPI strip: type, not tiles. The first cell leads."""
    cells = []
    for index, item in enumerate(items):
        unit = item.get("unit")
        unit_html = f'<span class="fa-unit">{esc(unit)}</span>' if unit else ""
        sub = item.get("sub")
        sub_html = f'<div class="fa-kpi-sub">{sub}</div>' if sub else ""
        lead = " fa-kpi--lead" if index == 0 else ""
        cells.append(
            f'<div class="fa-kpi{lead}">'
            f'<div class="fa-kpi-label">{esc(item["label"])}</div>'
            f'<div class="fa-kpi-value">{esc(item["value"])}{unit_html}</div>'
            f"{sub_html}</div>"
        )
    st.markdown(f'<div class="fa-kpis">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_html_ledger(columns, rows, highlight_first=False):
    """Rules-and-alignment table: grey sentence-case headers, numbers right-aligned."""
    head = "".join(
        f'<th class="{"n" if c.get("numeric") else ""}">{esc(c["label"])}</th>'
        for c in columns
    )
    body = []
    for index, row in enumerate(rows):
        selected = ' class="is-selected"' if highlight_first and index == 0 else ""
        cells = "".join(
            f'<td class="{"n" if c.get("numeric") else ""}">{row.get(c["key"], "—")}</td>'
            for c in columns
        )
        body.append(f"<tr{selected}>{cells}</tr>")
    st.markdown(
        f'<table class="fa-table"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>',
        unsafe_allow_html=True,
    )


def render_bar_list(rows, unit):
    """Horizontal bar list; the winner in ink, the rest in grey."""
    values = [r["value"] for r in rows if r["value"] is not None and pd.notna(r["value"])]
    top = max(values) if values and max(values) > 0 else 1.0
    items = []
    for row in rows:
        value = row["value"]
        missing = value is None or pd.isna(value)
        width = 0 if missing else max(2, min(100, round(100 * float(value) / top)))
        tone = "is-winner" if row.get("winner") else ""
        value_html = (
            '<span class="fa-muted">not scored</span>'
            if missing
            else f'{fmt(value)}<span class="fa-unit">{esc(unit)}</span>'
        )
        items.append(
            f'<div class="fa-bar {tone}">'
            f'<div class="fa-bar-head"><span class="fa-code">{esc(row["label"])}</span>'
            f'<span class="fa-bar-value">{value_html}</span></div>'
            f'<div class="fa-bar-track"><div class="fa-bar-fill" style="width:{width}%"></div></div>'
            f'<div class="fa-bar-note">{esc(row.get("note", ""))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="fa-bars">{"".join(items)}</div>', unsafe_allow_html=True)


def render_partition_strip(segments, note=None):
    """Signature element: the operating-slot timeline as proportional segments.

    segments: list of (label, slots, colour). Tiny segments keep a visible
    minimum width so the future horizon never disappears next to long history.
    """
    total = sum(max(0, s) for _, s, _ in segments) or 1
    columns = " ".join(f"{max(int(s), total * 0.025):.0f}fr" for _, s, _ in segments)
    track = "".join(
        f'<div class="fa-strip-seg" style="background:{color}" title="{esc(label)}: {int(slots):,} slots"></div>'
        for label, slots, color in segments
    )
    legend = "".join(
        f'<span><i style="background:{color}"></i>{esc(label)} <b>{int(slots):,}</b></span>'
        for label, slots, color in segments
    )
    note_html = f'<div class="fa-strip-note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="fa-strip"><div class="fa-strip-track" style="grid-template-columns:{columns}">{track}</div>'
        f'<div class="fa-strip-legend">{legend}<span class="fa-muted">slots</span></div>{note_html}</div>',
        unsafe_allow_html=True,
    )


def filter_dates(frame, start, end):
    if frame is None or len(frame) == 0:
        return frame.copy()

    if isinstance(frame, pd.Series):
        dates = pd.DatetimeIndex(frame.index).date
        mask = (dates >= start) & (dates <= end)
        return frame.loc[mask].copy()

    if "timestamp" in frame.columns:
        dates = pd.DatetimeIndex(frame["timestamp"]).date
    else:
        dates = pd.DatetimeIndex(frame.index).date

    mask = (dates >= start) & (dates <= end)
    return frame.loc[mask].copy()


def view_metrics(test):
    if test.empty:
        return evaluate([], [])

    return evaluate(
        test["actual"].to_numpy(dtype=float),
        test["prediction"].to_numpy(dtype=float),
    )


def headline_scores(actual, prediction):
    """Display scores from the shared evaluator, with a guide-compatible unpack shape."""
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    scores = evaluate(actual, prediction)
    scored = np.isfinite(actual) & np.isfinite(prediction)
    error = scores["WAPE %"]
    headline = {
        "Average target": float(actual[scored].mean()) if scored.any() else None,
        "Average forecast": float(prediction[scored].mean()) if scored.any() else None,
        "Error %": error,
        "Precision %": max(0.0, 100.0 - error) if error is not None else None,
    }

    class HeadlineMapping(dict):
        def __iter__(self):
            yield scores
            yield headline

    combined = HeadlineMapping(scores)
    combined.update(headline)
    return combined


def add_band(figure, frame, name, fillcolor=COLOR_BAND_TEST):
    if frame.empty:
        return
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["q10"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["q90"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=fillcolor,
            name=name,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )


def style_figure(fig, height):
    axis = dict(
        showgrid=False,
        zeroline=False,
        linecolor=LIGHT,
        tickcolor=LIGHT,
        tickfont=dict(family=FONT, size=11, color=MUTED),
        title_font=dict(family=FONT, size=11, color=MUTED),
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**{**axis, "showgrid": True, "gridcolor": GRID, "linecolor": "rgba(0,0,0,0)"})
    fig.update_layout(
        height=height,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=INK),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=LIGHT, font=dict(family=FONT, size=12, color=INK)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(size=12, color=MUTED), itemwidth=30,
        ),
        margin=dict(l=8, r=8, t=36, b=8),
    )
    return fig


def build_figure(
    history,
    prepared,
    test,
    future,
    unit,
    show_bands=True,
    show_baseline=False,
    show_prepared=True,
    nonnegative=False,
    show_difference=True,
    closed=None,
    difference_unit="absolute",
):
    percent = show_difference and difference_unit == "percent" and not test.empty
    fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": percent}]])

    if not test.empty:
        start, end = test["timestamp"].min(), test["timestamp"].max()
        fig.add_shape(
            type="rect", xref="x", yref="y domain", x0=start, x1=end, y0=0, y1=1,
            fillcolor=HOLDOUT_SHADE, line_width=0, layer="below",
        )
        fig.add_annotation(
            xref="x", yref="y domain", x=start, y=1, xanchor="left", yanchor="top",
            text="Holdout", showarrow=False, font=dict(size=11, color=MUTED),
        )

    if show_prepared and not prepared.empty:
        # Closed slots join the line so it drops to 0 on closed days.
        has_closed = closed is not None and not closed.empty
        line = prepared.combine_first(closed) if has_closed else prepared
        fig.add_trace(
            go.Scatter(
                x=line.index,
                y=line.to_numpy(),
                name="Prepared history",
                mode="lines",
                line=dict(color=COLOR_PREPARED, width=1.4),
                connectgaps=False,
                hovertemplate=f"Prepared: %{{y:,.2f}} {unit}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        filled = history.isna() & prepared.notna()
        if has_closed:
            filled &= ~prepared.index.isin(closed.index)
        if filled.any():
            fig.add_trace(
                go.Scatter(
                    x=prepared.index[filled],
                    y=prepared.loc[filled].to_numpy(),
                    mode="markers",
                    marker=dict(color=COLOR_FILLED, symbol="x-thin", size=7, line=dict(width=1.5, color=COLOR_FILLED)),
                    name="Filled values",
                    hovertemplate=f"Filled: %{{y:,.2f}} {unit}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    if not history.empty:
        fig.add_trace(
            go.Scatter(
                x=history.index,
                y=history.to_numpy(),
                mode="markers",
                marker=dict(color=COLOR_ACTUAL, size=3.5),
                name="Observed actuals",
                connectgaps=False,
                hovertemplate=f"Observed: %{{y:,.2f}} {unit}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if not test.empty:
        if show_bands:
            add_band(fig, test, "Holdout min–max predictions", fillcolor=COLOR_BAND_TEST)
        diff = test["prediction"] - test["actual"]
        fig.add_trace(
            go.Scatter(
                x=test["timestamp"],
                y=test["prediction"],
                name="Test prediction",
                mode="lines",
                line=dict(color=COLOR_TEST_PRED, width=1.8),
                customdata=np.column_stack([test["actual"].to_numpy(), diff.to_numpy()]),
                hovertemplate=(
                    f"Test prediction: %{{y:,.2f}} {unit}<br>"
                    f"Actual: %{{customdata[0]:,.2f}} {unit}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        if show_baseline and "baseline" in test.columns:
            fig.add_trace(
                go.Scatter(
                    x=test["timestamp"],
                    y=test["baseline"],
                    name="Last-value baseline",
                    mode="lines",
                    line=dict(color=COLOR_BASELINE, width=1.4, dash="dot"),
                    hovertemplate=f"Baseline: %{{y:,.2f}} {unit}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if show_difference:
            # Absolute gap on the same axis as the series. Slots without an observed
            # actual are compared with the prepared (filled) value, so the line is continuous.
            reference = test["actual"].to_numpy(dtype=float)
            if not prepared.empty:
                filled_ref = prepared.reindex(pd.DatetimeIndex(test["timestamp"])).to_numpy(dtype=float)
                reference = np.where(np.isnan(reference), filled_ref, reference)
            if "closed" in test:
                # Closed slots are forecast as closed, so there is no gap to show.
                closed_rows = test["closed"].to_numpy(dtype=bool)
                reference = np.where(closed_rows, test["prediction"].to_numpy(dtype=float), reference)
            gap = np.abs(test["prediction"].to_numpy(dtype=float) - reference)
            if percent:
                # Gap relative to the actual; a zero gap stays 0 even when the actual is 0.
                with np.errstate(divide="ignore", invalid="ignore"):
                    gap = np.where(gap == 0, 0.0, 100.0 * gap / np.abs(reference))
                gap[~np.isfinite(gap)] = np.nan
            fig.add_trace(
                go.Scatter(
                    x=test["timestamp"],
                    y=gap,
                    name="Difference %" if percent else "Difference",
                    mode="lines",
                    connectgaps=True,
                    line=dict(color=COLOR_DIFF, width=1.5),
                    hovertemplate=(
                        "Difference: %{y:,.1f}%<extra></extra>"
                        if percent
                        else f"Difference: %{{y:,.2f}} {unit}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
                secondary_y=percent,
            )

    if not future.empty:
        if show_bands:
            add_band(fig, future, "Forecast min–max predictions", fillcolor=COLOR_BAND_FUTURE)
        fig.add_trace(
            go.Scatter(
                x=future["timestamp"],
                y=future["prediction"],
                name="Future forecast",
                mode="lines",
                line=dict(color=COLOR_FUTURE, width=2.2, dash="dash"),
                customdata=np.column_stack([future["q10"].to_numpy(), future["q90"].to_numpy()]),
                hovertemplate=(
                    f"Forecast: %{{y:,.2f}} {unit}<br>"
                    f"Min–max predictions: %{{customdata[0]:,.2f}} – %{{customdata[1]:,.2f}}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        peak = future.loc[future["prediction"].idxmax()]
        fig.add_annotation(
            x=peak["timestamp"],
            y=float(peak["prediction"]),
            text=f"Peak {float(peak['prediction']):,.1f}",
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor=COLOR_FUTURE,
            ax=0,
            ay=-22,
            font=dict(size=11, color=INK),
            row=1,
            col=1,
        )

    style_figure(fig, height=620)
    fig.update_yaxes(nticks=6, title_text=f"{unit} per slot", secondary_y=False)
    if nonnegative or (show_difference and not test.empty and not percent):
        fig.update_yaxes(rangemode="tozero", secondary_y=False)
    if percent:
        fig.update_yaxes(
            title_text="Difference %", rangemode="tozero", showgrid=False, nticks=6,
            title_font=dict(color=COLOR_DIFF), secondary_y=True,
        )
    fig.update_layout(margin=dict(l=8, r=8, t=56, b=8))
    return fig


WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def weekday_errors(test):
    """Holdout error per weekday on scored (observed, open) slots."""
    test = _open_rows(test)
    days = pd.DatetimeIndex(test["timestamp"]).dayofweek
    rows = []
    for day in sorted(set(days)):
        part = test.loc[days == day]
        scores = headline_scores(part["actual"], part["prediction"])
        if scores["observations"]:
            rows.append({
                "weekday": WEEKDAYS[day],
                "slots": scores["observations"],
                "MAE": scores["MAE"],
                "Error %": scores["Error %"],
                "Bias": scores["Bias"],
            })
    return pd.DataFrame(rows, columns=["weekday", "slots", "MAE", "Error %", "Bias"])


def forecast_export(future):
    """Forecast table for planning: wall-clock timestamps, readable column names."""
    frame = future.copy()
    stamps = pd.DatetimeIndex(frame["timestamp"])
    frame["timestamp"] = stamps.tz_localize(None) if stamps.tz is not None else stamps
    if "day_type" in frame:
        frame["day_type"] = frame["day_type"].fillna("").map(lambda kind: DAY_TYPES.get(kind, ""))
    columns = {
        "timestamp": "timestamp",
        "target": "target",
        "prediction": "prediction",
        "q10": "min prediction",
        "q90": "max prediction",
        "closed": "closed",
        "day_type": "day type",
        "adjustment": "holiday adjustment",
    }
    frame = frame[[c for c in columns if c in frame]].rename(columns=columns)
    return frame.sort_values(["target", "timestamp"], kind="stable").reset_index(drop=True)


def excel_bytes(frame, sheet="Forecast"):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name=sheet, index=False)
    return buffer.getvalue()


def _slot_label(value):
    return pd.Timestamp(value).strftime("%a %d %b %H:%M")


def _open_rows(frame):
    return frame.loc[~frame["closed"].astype(bool)] if "closed" in frame else frame


def render_dashboard(result, history, prepared, quality, targets, settings, finding_slot=None):
    if len(targets) > 1:
        selected = st.segmented_control(
            "Target series", targets, default=targets[0], key="dash_target"
        ) or targets[0]
    else:
        selected = targets[0]

    options = settings[selected]
    unit = options.get("unit", selected)
    is_volume = options.get("kind") in ("count", "nonnegative")

    test_all = result["test"].loc[result["test"]["target"].eq(selected)].copy()
    future_all = result["future"].loc[result["future"]["target"].eq(selected)].copy()
    open_test = _open_rows(test_all)
    open_future = _open_rows(future_all)
    observed_all = history[selected]
    prepared_all = prepared[selected]
    closed_index = result.get("closed")
    closed_index = pd.DatetimeIndex([], tz=prepared_all.index.tz) if closed_index is None else closed_index
    if "closed" in quality:
        closed_index = closed_index.union(quality.index[quality["closed"].astype(bool)])
    closed_all = pd.Series(
        0.0 if options["nonnegative"] else np.nan,
        index=closed_index,
        dtype=float,
    )
    summary = result["selection_summary"].loc[result["selection_summary"]["target"].eq(selected)].iloc[0]
    candidates = result["selection_candidates"].loc[result["selection_candidates"]["target"].eq(selected)].copy()
    folds = result["validation_folds"].loc[result["validation_folds"]["target"].eq(selected)].copy()

    model_head = headline_scores(test_all["actual"], test_all["prediction"])
    base_head = headline_scores(test_all["actual"], test_all["baseline"])
    mae, base_mae = model_head["MAE"], base_head["MAE"]
    observations = model_head["observations"]

    policy = str(summary["selected_policy"])
    fallback = summary["selection_status"] == "fallback"
    winner = candidates.loc[candidates["selected"].astype(bool)] if "selected" in candidates else candidates.iloc[:0]
    winner_mae = winner["validation_MAE"].iloc[0] if not winner.empty else None
    folds_used = int(folds["used"].astype(bool).sum()) if "used" in folds else 0

    peak = open_future.loc[open_future["prediction"].idxmax()] if not open_future.empty else None
    horizon = len(open_future)

    # The change against the baseline, computed from the two values as displayed.
    change_html, change_text = "", ""
    if mae is not None and base_mae is not None and pd.notna(mae) and pd.notna(base_mae) and float(base_mae) > 0:
        shown_mae, shown_base = round(float(mae), 2), round(float(base_mae), 2)
        change = 100.0 * (shown_mae - shown_base) / shown_base
        better = change <= 0
        change_text = f"{abs(change):.1f}% {'lower' if better else 'higher'} than the last-value baseline ({shown_base:,.2f})"
        change_html = (
            f'<span class="fa-delta fa-delta--{"pos" if better else "neg"}">'
            f'{"▼" if better else "▲"} {abs(change):.1f}%</span> vs baseline {shown_base:,.2f}'
        )

    precision, base_precision = model_head["Precision %"], base_head["Precision %"]
    if finding_slot is not None and peak is not None:
        precision_text = (
            f"Holdout precision is <b>{fmt(precision, 1)}%</b> (error {fmt(model_head['Error %'], 1)}%), "
            if precision is not None else ""
        )
        finding_slot.markdown(
            f'<p class="fa-finding"><b>{esc(selected)}</b> peaks at <b>{fmt(peak["prediction"], 1)} {esc(unit)}</b> '
            f'on {esc(_slot_label(peak["timestamp"]))}. {precision_text}and MAE {fmt(mae)} {esc(unit)} is '
            f'{esc(change_text) if change_text else "not comparable to the baseline"}, over {observations:,} observed slots.</p>',
            unsafe_allow_html=True,
        )

    # Headline scores on the holdout: average target, error %, precision %, MAE.
    future_mean = float(open_future["prediction"].mean()) if horizon else None
    precision_sub = "No observed volume to score"
    if precision is not None:
        precision_sub = "100 − error %"
        if base_precision is not None:
            gain = round(precision, 1) - round(base_precision, 1)
            tone = "pos" if gain >= 0 else "neg"
            precision_sub = (
                f'<span class="fa-delta fa-delta--{tone}">{"▲" if gain >= 0 else "▼"} {abs(gain):.1f} pts</span>'
                f" vs baseline {fmt(base_precision, 1)}%"
            )
    render_kpi_strip([
        {
            "label": "Average target",
            "value": fmt(model_head["Average target"]),
            "unit": unit,
            "sub": f"Observed holdout mean · predicted {fmt(model_head['Average forecast'])} · next {horizon:,} slots {fmt(future_mean)}",
        },
        {
            "label": "Error %",
            "value": fmt(model_head["Error %"], 1),
            "unit": "%",
            "sub": f"Absolute error ÷ actual volume · baseline {fmt(base_head['Error %'], 1)}%",
        },
        {"label": "Precision %", "value": fmt(precision, 1), "unit": "%", "sub": precision_sub},
        {"label": "MAE", "value": fmt(mae), "unit": unit, "sub": change_html or "No baseline score"},
    ])

    # Signature element: where each slot of this target went.
    cutoff = int(result["cutoff"])
    context_slots = int(summary["test_context_slots"])
    natural_holdout = len(prepared_all) - int(len(prepared_all) * 0.8)
    note = (
        f"Holdout capped to the latest {len(open_test):,} slots (20% would be {natural_holdout:,}); "
        "one TimesFM call forecasts at most 2,048 slots."
        if len(open_test) < natural_holdout else None
    )
    render_partition_strip(
        [
            ("Earlier history", max(0, cutoff - context_slots), SEG_POOL),
            (f"Context {policy}", context_slots, SEG_CONTEXT),
            ("Holdout", len(open_test), SEG_HOLDOUT),
            ("Forecast", horizon, SEG_FUTURE),
        ],
        note=note,
    )

    with st.container(key="card_forecast_chart"):
        card_head(
            "Forecast against history",
            sub="History in slate, holdout prediction in teal, forecast in blue, gap between prediction and actual in amber.",
        )
        c1, c2, c3 = st.columns([4, 1, 1], gap="small", vertical_alignment="center")
        view = c1.segmented_control(
            "View", VIEW_OPTIONS, default="Recent", key="dash_view", label_visibility="collapsed"
        ) or "Recent"
        with c2.popover("Layers", width="stretch"):
            show_prepared = st.checkbox("Prepared history", value=True, key="layer_prepared")
            show_bands = st.checkbox("Min–max prediction bands", value=True, key="layer_bands")
            show_difference = st.checkbox("Difference line", value=True, key="layer_difference")
            difference_unit = st.radio(
                "Difference as", ["absolute", "percent"], horizontal=True, key="layer_difference_unit",
                format_func={"absolute": f"Gap ({unit})", "percent": "% of actual"}.get,
                disabled=not show_difference,
            )
            show_baseline = st.checkbox("Last-value baseline", value=False, key="layer_baseline")
        with c3.popover("Dates", width="stretch"):
            use_dates = st.checkbox("Limit to a date window", key="layer_dates")
            span = observed_all.index.append(pd.DatetimeIndex(future_all["timestamp"]))
            first, last = span.min().date(), span.max().date()
            window = st.date_input(
                "Date window", value=(first, last), min_value=first, max_value=last,
                disabled=not use_dates, key="layer_window",
            )

        observed, ready, test, future = observed_all, prepared_all, test_all, future_all
        if view == "Recent":
            keep = max(4 * max(horizon, 1), 192)
            observed, ready = observed_all.iloc[-keep:], prepared_all.iloc[-keep:]
            test = test_all.loc[test_all["timestamp"] >= observed.index.min()]
        elif view == "Holdout check":
            if not test_all.empty:
                start = test_all["timestamp"].min()
                observed, ready = observed_all.loc[start:], prepared_all.loc[start:]
            future = future_all.iloc[:0]
        elif view == "Forecast only":
            observed, ready, test = observed_all.iloc[:0], prepared_all.iloc[:0], test_all.iloc[:0]

        if use_dates and isinstance(window, (list, tuple)) and len(window) == 2:
            observed = filter_dates(observed, *window)
            ready = filter_dates(ready, *window)
            test = filter_dates(test, *window)
            future = filter_dates(future, *window)

        if observed.dropna().empty and ready.dropna().empty and test.empty and future.empty:
            st.markdown(
                '<div class="fa-empty">Nothing falls inside this view and date window. '
                "Widen the window or switch to Full history.</div>",
                unsafe_allow_html=True,
            )
        else:
            closed_view = closed_all.iloc[:0]
            if not ready.empty:
                closed_view = closed_all.loc[ready.index.min():ready.index.max()]
            fig = build_figure(
                observed, ready, test, future, unit=unit,
                show_bands=show_bands, show_baseline=show_baseline,
                show_prepared=show_prepared, nonnegative=options["nonnegative"],
                show_difference=show_difference, closed=closed_view, difference_unit=difference_unit,
            )
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

    peaks_col, context_col = st.columns(2, gap="medium")
    with peaks_col, st.container(key="card_peaks"):
        card_head("Busiest forecast slots", meta=f"Top 5 of {horizon:,}")
        if open_future.empty:
            st.markdown('<div class="fa-empty">No forecast slots.</div>', unsafe_allow_html=True)
        else:
            rows = [
                {
                    "slot": esc(_slot_label(r["timestamp"])),
                    "pred": fmt(r["prediction"], 1),
                    "band": f'{fmt(r["q10"], 1)}–{fmt(r["q90"], 1)}',
                }
                for _, r in open_future.nlargest(5, "prediction").iterrows()
            ]
            render_html_ledger(
                [
                    {"key": "slot", "label": "Slot"},
                    {"key": "pred", "label": unit, "numeric": True},
                    {"key": "band", "label": "Min–max predictions", "numeric": True},
                ],
                rows,
                highlight_first=True,
            )

    with context_col, st.container(key="card_context"):
        card_head(
            "Context TimesFM used",
            meta=pill("Fallback", "warning") if fallback else pill("Chosen on validation", "positive"),
        )
        kv = [
            ("Policy", f'<span class="fa-code">{esc(policy)}</span>'),
            ("Slots fed for the holdout", f"{context_slots:,}"),
            ("Slots fed for the forecast", f"{int(summary['future_context_slots']):,}"),
            ("Validation folds used", f"{folds_used:,}"),
            ("Validation MAE", f'{fmt(winner_mae)}<span class="fa-unit">{esc(unit)}</span>'),
            ("Model capacity", f"{int(result['capacity']):,}"),
        ]
        st.markdown(
            '<div class="fa-kv">' + "".join(
                f"<div><span>{esc(k)}</span><span>{v}</span></div>" for k, v in kv
            ) + "</div>",
            unsafe_allow_html=True,
        )
        if fallback:
            st.caption(str(summary["reason"]))

    with st.container(key="card_accuracy"):
        card_head(
            "Holdout accuracy",
            sub=f"{observations:,} observed slots; imputed slots are not scored. Precision % = 100 − error %.",
        )
        rows = []
        for name, head in (("TimesFM", model_head), ("Last-value baseline", base_head)):
            rows.append({
                "model": esc(name),
                "obs": f'{int(head["observations"]):,}',
                "avg_target": fmt(head["Average target"]),
                "avg_pred": fmt(head["Average forecast"]),
                "mae": fmt(head["MAE"]),
                "error": f'{fmt(head["Error %"], 1)}%' if head["Error %"] is not None else "—",
                "precision": f'{fmt(head["Precision %"], 1)}%' if head["Precision %"] is not None else "—",
                "rmse": fmt(head["RMSE"]),
                "bias": fmt(head["Bias"], signed=True),
            })
        render_html_ledger(
            [
                {"key": "model", "label": "Model"},
                {"key": "obs", "label": "Slots", "numeric": True},
                {"key": "avg_target", "label": f"Avg target ({unit})", "numeric": True},
                {"key": "avg_pred", "label": "Avg predicted", "numeric": True},
                {"key": "mae", "label": "MAE", "numeric": True},
                {"key": "error", "label": "Error %", "numeric": True},
                {"key": "precision", "label": "Precision %", "numeric": True},
                {"key": "rmse", "label": "RMSE", "numeric": True},
                {"key": "bias", "label": "Bias", "numeric": True},
            ],
            rows,
            highlight_first=True,
        )

    effects = result.get("day_effects")
    effects = (
        effects.loc[effects["target"].eq(selected) & effects["stage"].eq("future")]
        if effects is not None and len(effects) else None
    )
    has_effects = effects is not None and not effects.empty
    weekday_col, effects_col = st.columns(2, gap="medium") if has_effects else (st.container(), None)

    with weekday_col, st.container(key="card_weekday"):
        card_head(
            "Error by weekday",
            sub="Holdout MAE per weekday. One weekday far worse than the others points to a pattern "
            "the forecast misses, such as a shifted week or an unmarked closure.",
        )
        by_day = weekday_errors(test_all)
        if by_day.empty:
            st.markdown('<div class="fa-empty">No scored holdout slots.</div>', unsafe_allow_html=True)
        else:
            labels = [f"{fmt(e, 1)}%" if e is not None and pd.notna(e) else "" for e in by_day["Error %"]]
            chart = go.Figure(go.Bar(
                x=by_day["weekday"], y=by_day["MAE"], marker_color=COLOR_TEST_PRED, marker_line_width=0,
                text=labels, textposition="outside", cliponaxis=False, name="MAE",
                customdata=np.column_stack([by_day["Bias"], by_day["slots"]]),
                hovertemplate=(
                    f"%{{x}}: MAE %{{y:,.2f}} {unit}<br>Bias %{{customdata[0]:+,.2f}} {unit}"
                    "<br>%{customdata[1]:,} slots<extra></extra>"
                ),
            ))
            style_figure(chart, height=280)
            chart.update_yaxes(title_text=f"MAE ({unit})", nticks=5, rangemode="tozero")
            chart.update_layout(showlegend=False, hovermode="closest", margin=dict(l=8, r=8, t=24, b=8))
            st.plotly_chart(chart, width="stretch", config={"displaylogo": False})
            st.caption("Labels show error % per weekday. Hover for bias: positive means over-forecast.")

    if has_effects:
        with effects_col, st.container(key="card_effects"):
            card_head(
                "Days around holidays",
                sub="Volume on these days compared with the same weekday in nearby normal weeks, "
                "learned from history and applied to the forecast.",
            )
            rows = []
            for row in effects.itertuples():
                affected = int(open_future.get("day_type", pd.Series(dtype=object)).eq(row.day_type).sum())
                applied = pd.notna(row.factor)
                rows.append({
                    "type": esc(DAY_TYPES.get(row.day_type, row.day_type)),
                    "events": f"{int(row.events):,}",
                    "effect": fmt(100.0 * (row.factor - 1), 0, signed=True) + "%" if applied
                    else '<span class="fa-muted">too few</span>',
                    "slots": f"{affected:,}" if affected else '<span class="fa-muted">0</span>',
                })
            render_html_ledger(
                [
                    {"key": "type", "label": "Day type"},
                    {"key": "events", "label": "Seen in history", "numeric": True},
                    {"key": "effect", "label": "Effect", "numeric": True},
                    {"key": "slots", "label": "Forecast slots", "numeric": True},
                ],
                rows,
            )
            if "adjustment" in test_all and "unadjusted" in test_all:
                adjusted = open_test.loc[open_test["adjustment"].ne(1.0) & open_test["actual"].notna()]
                if adjusted.empty:
                    st.caption("No adjusted day in the holdout to check the effect against.")
                else:
                    before = headline_scores(adjusted["actual"], adjusted["unadjusted"])["MAE"]
                    after = headline_scores(adjusted["actual"], adjusted["prediction"])["MAE"]
                    st.caption(
                        f"Holdout check on {len(adjusted):,} adjusted slots (effects learned before the holdout): "
                        f"MAE {fmt(before)} → {fmt(after)} {unit}."
                    )

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="card_statistics"):
        card_head("Forecast statistics", sub=f"Next {horizon:,} open slots, compared with the latest {horizon:,} observed.")
        if open_future.empty:
            st.markdown('<div class="fa-empty">No forecast slots.</div>', unsafe_allow_html=True)
        else:
            low = open_future.loc[open_future["prediction"].idxmin()]
            recent = observed_all.dropna().iloc[-horizon:]
            recent_mean = float(recent.mean()) if len(recent) else None
            shift = (
                f"{fmt(100.0 * (future_mean - recent_mean) / recent_mean, 1, signed=True)}%"
                if recent_mean else "—"
            )
            stats = [
                ("Forecast total", f'{fmt(open_future["prediction"].sum(), 0)}<span class="fa-unit">{esc(unit)}</span>')
                if is_volume else None,
                ("Average", f'{fmt(future_mean)}<span class="fa-unit">{esc(unit)}</span>'),
                ("Median", f'{fmt(open_future["prediction"].median())}<span class="fa-unit">{esc(unit)}</span>'),
                ("Peak", f'{fmt(peak["prediction"], 1)} · {esc(_slot_label(peak["timestamp"]))}'),
                ("Lowest", f'{fmt(low["prediction"], 1)} · {esc(_slot_label(low["timestamp"]))}'),
                ("Standard deviation", fmt(open_future["prediction"].std(ddof=0))),
                ("Average min–max prediction width", fmt((open_future["q90"] - open_future["q10"]).mean())),
                ("Closed slots in the horizon",
                 f"{len(future_all) - horizon:,} ({'forecast 0' if options['nonnegative'] else 'left empty'})")
                if len(future_all) > horizon else None,
                ("Recent observed average", fmt(recent_mean)),
                ("Change vs recent average", shift),
            ]
            st.markdown(
                '<div class="fa-kv">' + "".join(
                    f"<div><span>{esc(k)}</span><span>{v}</span></div>" for k, v in filter(None, stats)
                ) + "</div>",
                unsafe_allow_html=True,
            )

    with right, st.container(key="card_candidates"):
        card_head("Context candidates", sub="Mean validation MAE per candidate; lowest wins.")
        ordered = candidates.sort_values("validation_MAE", na_position="last")
        render_bar_list(
            [
                {
                    "label": c["policy"],
                    "value": c["validation_MAE"],
                    "winner": bool(c["selected"]),
                    "note": f'{int(c["effective_slots_latest"]):,} slots' + ("" if bool(c["complete"]) else f' · {c["reason"]}'),
                }
                for _, c in ordered.iterrows()
            ],
            unit=unit,
        )

    with st.container(key="card_detail"):
        card_head("Detail tables and exports")
        forecast_tab, holdout_tab, context_tab, profile_tab, export_tab = st.tabs(
            ["Forecast", "Holdout slots", "Context selection", "Volume profile", "Exports"]
        )
        number = st.column_config.NumberColumn(format="%.2f")
        bounds = {
            "q10": st.column_config.NumberColumn("min prediction", format="%.2f"),
            "q90": st.column_config.NumberColumn("max prediction", format="%.2f"),
        }

        with forecast_tab:
            export = forecast_export(result["future"])
            d1, d2, _ = st.columns([1, 1, 2], gap="small")
            d1.download_button(
                "Download forecast (.csv)",
                data=export.to_csv(index=False).encode("utf-8"),
                file_name="forecast.csv", mime="text/csv", width="stretch", key="export_forecast_csv",
            )
            d2.download_button(
                "Download forecast (.xlsx)",
                data=excel_bytes(export),
                file_name="forecast.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch", key="export_forecast_xlsx",
            )
            st.caption("All targets, every slot of the horizon including closed ones, in local time.")
            st.dataframe(
                future_all[[
                    c for c in ("step", "timestamp", "prediction", "q10", "q90", "closed", "day_type", "adjustment")
                    if c in future_all
                ]],
                width="stretch", hide_index=True, height=320,
                column_config={"prediction": number, **bounds},
            )

        with holdout_tab:
            scores = headline_scores(test["actual"], test["prediction"])
            st.caption(
                f"In the chart's view: {scores['observations']:,} scored slots, average target "
                f"{fmt(scores['Average target'])} {unit}, error {fmt(scores['Error %'], 1)}%, "
                f"precision {fmt(scores['Precision %'], 1)}%, MAE {fmt(scores['MAE'])} {unit}."
            )
            st.dataframe(
                test_all.drop(columns=["target"]),
                width="stretch", hide_index=True, height=320,
                column_config={
                    **{k: number for k in ["actual", "prediction", "baseline", "difference", "absolute_error"]},
                    **bounds,
                },
            )

        with context_tab:
            st.dataframe(result["selection_summary"].loc[result["selection_summary"]["target"].eq(selected)], width="stretch", hide_index=True)
            st.dataframe(candidates, width="stretch", hide_index=True, column_config={"validation_MAE": number})
            st.dataframe(folds, width="stretch", hide_index=True)

        with profile_tab:
            series = observed.dropna()
            if series.empty:
                st.markdown('<div class="fa-empty">No observed values in this view.</div>', unsafe_allow_html=True)
            else:
                p1, p2 = st.columns([1, 2], gap="small")
                p1.dataframe(series.describe().to_frame(name=f"{selected} ({unit})"), width="stretch")
                index = pd.DatetimeIndex(series.index)
                if index.hour.nunique() > 1:
                    hourly = series.groupby(index.hour).agg(["mean", "median"])
                    profile = go.Figure()
                    profile.add_trace(go.Bar(x=hourly.index, y=hourly["mean"], name="Mean", marker_color=INK, marker_line_width=0))
                    profile.add_trace(go.Scatter(x=hourly.index, y=hourly["median"], name="Median", mode="lines", line=dict(color=GREY, width=2)))
                    style_figure(profile, height=280)
                    profile.update_xaxes(title_text="Hour of day", dtick=2)
                    profile.update_yaxes(title_text=unit, nticks=5, rangemode="tozero" if options["nonnegative"] else "normal")
                else:
                    profile = go.Figure(go.Histogram(x=series.to_numpy(), nbinsx=24, marker_color=INK, marker_line_width=0, name="Slots"))
                    style_figure(profile, height=280)
                    profile.update_xaxes(title_text=unit)
                    profile.update_yaxes(title_text="Slots", nticks=5)
                p2.plotly_chart(profile, width="stretch", config={"displaylogo": False})

        with export_tab:
            st.caption("The archive holds run.json, prepared history, candidates, validation folds and every prediction.")
            e1, e2, e3 = st.columns(3, gap="small")
            e1.download_button(
                "test_predictions.csv",
                data=result["test"].to_csv(index=False).encode("utf-8"),
                file_name="test_predictions.csv", mime="text/csv", width="stretch",
            )
            e2.download_button(
                "future_predictions.csv",
                data=result["future"].to_csv(index=False).encode("utf-8"),
                file_name="future_predictions.csv", mime="text/csv", width="stretch",
            )
            e3.download_button(
                "metrics.csv",
                data=result["metrics"].to_csv(index=False).encode("utf-8"),
                file_name="metrics.csv", mime="text/csv", width="stretch",
            )
