import hashlib
import io
import json
import os
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.dashboard import (
    COLOR_ACTUAL,
    COLOR_FILLED,
    COLOR_PREPARED,
    SEG_FUTURE,
    SEG_HOLDOUT,
    SEG_POOL,
    card_head,
    esc,
    fmt,
    pill,
    render_dashboard,
    render_html_ledger,
    render_kpi_strip,
    render_partition_strip,
    style_figure,
)
from frontend.api_client import (
    delete_job,
    delete_setup,
    download_job_archive,
    find_setup,
    get_config,
    inspect_data,
    list_jobs,
    load_job,
    prepare_history as prepare_series,
    run_forecast,
    save_setup,
)
from frontend.data import numeric_candidates, suggest_time_column


APP_VERSION = "ready-series-auto-context-v6-holiday-effects"
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_ROWS = 200_000
JOBS_SHOWN = 50
ENCODINGS = ["utf-8-sig", "cp1252", "latin-1", "utf-16"]
DELIMITERS = {"Comma": ",", "Semicolon": ";", "Tab": "\t", "Pipe": "|"}

# Widget keys remembered per file (see backend/setups.py).
IMPORT_KEYS = ["imp_encoding", "imp_delimiter", "imp_decimal", "imp_sheet"]
SETUP_KEYS = [
    "time_column", "targets", "date_format", "timezone", "frequency",
    "weekdays", "opening", "closing", "country", "subdivision", "close_holidays",
    "holiday_effects", "timeline_ok", "horizon",
]
TARGET_PREFIXES = ("kind_", "unit_", "fill_")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Product mark: a history line in ink that continues as a dashed forecast in the one hue.
PRODUCT_MARK = (
    '<svg width="22" height="22" viewBox="0 0 22 22" fill="none" aria-hidden="true">'
    '<path d="M2 15L6 10.5L9 13L12 8" stroke="#141414" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M12 8L16 10L20 4.5" stroke="#1d5fbf" stroke-width="2" stroke-linecap="round" stroke-dasharray="2.4 2.6"/>'
    '<path d="M2 19.5H20" stroke="#c4c4c4" stroke-width="1.2" stroke-linecap="round"/>'
    "</svg>"
)

STEPS = [
    (1, "Upload history"),
    (2, "Columns and timescale"),
    (3, "Operating calendar"),
    (4, "Prepared history"),
    (5, "Forecast run"),
]


st.set_page_config(
    page_title="Forecast Studio",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_data(show_spinner=False)
def backend_config():
    return get_config()


BACKEND_CONFIG = backend_config()
FREQUENCIES = BACKEND_CONFIG["frequencies"]
MAX_FORECAST_HORIZON = BACKEND_CONFIG["max_forecast_horizon"]
SELECTION_VERSION = BACKEND_CONFIG["selection_version"]
HOLDOUT_FRACTION = BACKEND_CONFIG["holdout_fraction"]


def inject_css(page):
    """Taste Skill v2 achromatic-ledger tokens for the custom HTML and widget states.

    Base colours, fonts and radii come from frontend/.streamlit/config.toml so native
    widgets and this CSS share one palette. On the results page the setup cards
    stay rendered (so every setting and the upload survive) but are hidden.
    """
    page_css = ".st-key-page_setup { display: none !important; }" if page != "setup" else ""
    st.markdown(
        """
        <style>
        :root {
            --ground: #f2f4f7; --surface: #ffffff; --raised: #eeeeee;
            --border: #e6e6e6; --rule: #f0f0f0; --control: #d4d4d4;
            --text: #0a0a0a; --muted: #6b6b6b; --ink: #141414; --hue: #1d5fbf;
            --positive: #2e7d32; --negative: #c4242a;
            --radius-card: 8px; --radius-control: 6px;
        }
        .stApp { font-variant-numeric: tabular-nums; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stMainBlockContainer"] { padding: 2rem 2.5rem 4rem; max-width: 1480px; }
        [data-testid="stSidebarContent"] { padding-top: 0.25rem; }

        /* Breathing room: more air between blocks on the page than inside a card */
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: 1.5rem; }
        [data-testid="stMainBlockContainer"] div[class*="st-key-card_"],
        [data-testid="stMainBlockContainer"] div[class*="st-key-card_"] [data-testid="stVerticalBlock"] { gap: 1rem; }

        /* Cards: white sheets on the blue-grey ground, 1px edge, no shadow */
        div[class*="st-key-card_"] {
            background: var(--surface); border: 1px solid var(--border);
            border-radius: var(--radius-card); padding: 24px 28px 26px;
        }
        div[class*="st-key-card_"] [data-testid="stExpander"] details { background: var(--surface); }
        div[class*="st-key-card_"] .fa-strip { border: 0; padding: 6px 0 0; }
        div[class*="st-key-card_"] .fa-kpi { background: #fafafa; }

        /* Home: the product mark and name centred, one action under them */
        .fa-hero { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 10vh 0 4px; }
        .fa-hero-mark svg { width: 104px; height: 104px; display: block; }
        .fa-hero-name { font-size: 46px; font-weight: 500; letter-spacing: -0.025em; line-height: 1.1; margin-top: 22px; color: var(--text); }
        .fa-hero-line { font-size: 16px; color: var(--muted); margin-top: 14px; max-width: 54ch; line-height: 1.5; }
        .fa-hero-scope { font-size: 12px; color: var(--muted); margin-top: 10px; }
        .st-key-home_new button { min-height: 46px; font-size: 15px; }
        .fa-hero-note { text-align: center; font-size: 13px; color: var(--muted); margin-top: -8px; }
        """ + page_css + """

        /* Buttons: one near-black primary, grey secondary with a visible edge */
        button[data-testid="stBaseButton-primary"] {
            background: var(--ink); border: 1px solid var(--ink); color: #ffffff; font-weight: 500;
        }
        button[data-testid="stBaseButton-primary"]:hover {
            background: #2e2e2e; border-color: #2e2e2e; color: #ffffff;
        }
        button[data-testid="stBaseButton-secondary"],
        [data-testid="stPopover"] button,
        [data-testid="stFileUploaderDropzone"] button {
            background: #e5e5e5; border: 1px solid var(--control); color: var(--text); font-weight: 500;
        }
        button[data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stPopover"] button:hover,
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #d9d9d9; border-color: #b5b5b5; color: var(--text);
        }
        button[data-testid^="stBaseButton"]:disabled,
        button[data-testid^="stBaseButton"]:disabled:hover {
            background: #f0f0f0; border: 1px dashed #c4c4c4; color: #6b6b6b; opacity: 1;
        }
        button[data-testid^="stBaseButton"]:focus-visible {
            outline: 2px solid var(--hue); outline-offset: 2px;
        }
        button[data-testid="stBaseButton-segmented_control"] {
            background: var(--surface); border-color: var(--control); color: var(--text);
        }
        button[data-testid="stBaseButton-segmented_controlActive"] {
            background: var(--ink); border-color: var(--ink); color: #ffffff;
        }
        button[data-testid="stBaseButton-segmented_controlActive"] p { color: #ffffff; }
        [data-testid="stFileUploaderDropzone"] {
            background: #fafafa; border: 1px dashed #c4c4c4; border-radius: var(--radius-card);
        }
        [data-testid="stExpander"] details { border-color: var(--border); border-radius: var(--radius-card); }

        /* Title row */
        .fa-h1 { font-size: 24px; font-weight: 500; letter-spacing: -0.01em; margin: 0; padding: 0; line-height: 1.25; }
        .fa-finding { font-size: 14px; color: var(--muted); margin: 6px 0 0; max-width: 78ch; }
        .fa-finding b { color: var(--text); font-weight: 600; }
        .fa-section { font-size: 13px; color: var(--muted); margin: 8px 0 -8px; }

        /* Card heads */
        .fa-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 6px; }
        .fa-card-title { font-size: 16px; font-weight: 500; color: var(--text); line-height: 1.3; }
        .fa-card-sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
        .fa-card-meta { font-size: 12px; color: var(--muted); white-space: nowrap; }
        .fa-step-head { display: flex; align-items: baseline; gap: 12px; }
        .fa-step-n { font-size: 12px; color: var(--muted); min-width: 18px; }

        /* Pills */
        .fa-pill { display: inline-flex; align-items: center; height: 22px; padding: 0 8px; border-radius: 4px;
                   font-size: 12px; font-weight: 500; white-space: nowrap; }
        .fa-pill--positive { background: #dcfae5; color: #04250e; }
        .fa-pill--negative { background: #ffedea; color: #831c1e; }
        .fa-pill--warning { background: #fffbeb; color: #92400e; }
        .fa-pill--neutral { background: #eeeeee; color: #3d3d3d; }
        .fa-pills { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 2px; }

        /* KPI row: separate cells with air between them */
        .fa-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 10px; }
        .fa-kpi { padding: 18px 22px; min-width: 0; background: var(--surface);
                  border: 1px solid var(--border); border-radius: var(--radius-card); }
        .fa-kpi-label { font-size: 12px; color: var(--muted); }
        .fa-kpi-value { font-size: 26px; font-weight: 400; line-height: 1.2; margin-top: 4px; color: var(--text);
                        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .fa-kpi--lead .fa-kpi-value { font-size: 30px; font-weight: 500; }
        .fa-kpi-sub { font-size: 13px; color: var(--muted); margin-top: 6px; line-height: 1.45; }
        .fa-unit { font-size: 12px; font-weight: 400; color: var(--muted); margin-left: 4px; }
        .fa-kpi-value .fa-unit { font-size: 14px; }
        .fa-delta { font-weight: 500; }
        .fa-delta--pos { color: var(--positive); }
        .fa-delta--neg { color: var(--negative); }

        /* Ledger tables */
        .fa-table { width: 100%; border-collapse: collapse; font-size: 13px; }
        .fa-table th { font-size: 12px; font-weight: 400; color: var(--muted); text-align: left; height: 30px;
                       padding: 0 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
        .fa-table td { height: 38px; padding: 0 8px; border-bottom: 1px solid var(--rule); color: var(--text); white-space: nowrap; }
        .fa-table th:first-child, .fa-table td:first-child { padding-left: 0; }
        .fa-table th:last-child, .fa-table td:last-child { padding-right: 0; }
        .fa-table tr:last-child td { border-bottom: 0; }
        .fa-table .n { text-align: right; }
        .fa-table tr.is-selected td { font-weight: 500; }

        /* Bar list */
        .fa-bars { display: flex; flex-direction: column; gap: 12px; }
        .fa-bar-head { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); }
        .fa-bar-value { color: var(--text); }
        .fa-bar-track { height: 6px; background: #f0f0f0; border-radius: 3px; margin-top: 5px; overflow: hidden; }
        .fa-bar-fill { height: 100%; background: #c4c4c4; border-radius: 3px; }
        .fa-bar-note { font-size: 12px; color: var(--muted); margin-top: 3px; }
        .fa-bar.is-winner .fa-bar-head, .fa-bar.is-winner .fa-bar-head .fa-code { color: var(--text); font-weight: 500; }
        .fa-bar.is-winner .fa-bar-fill { background: var(--ink); }

        /* Slot partition strip (signature element) */
        .fa-strip { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-card); padding: 18px 24px; margin-bottom: 10px; }
        .fa-strip-track { display: grid; gap: 3px; height: 10px; }
        .fa-strip-seg { border-radius: 2px; }
        .fa-strip-legend { display: flex; flex-wrap: wrap; gap: 6px 20px; margin-top: 10px; font-size: 13px; color: var(--muted); }
        .fa-strip-legend i { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 6px; }
        .fa-strip-legend b { color: var(--text); font-weight: 500; margin-left: 4px; }
        .fa-strip-note { font-size: 12px; color: #92400e; margin-top: 8px; }

        /* Key-value list */
        .fa-kv > div { display: flex; justify-content: space-between; gap: 12px; height: 34px; align-items: center;
                       border-bottom: 1px solid var(--rule); font-size: 13px; }
        .fa-kv > div:last-child { border-bottom: 0; }
        .fa-kv > div > span:first-child { color: var(--muted); }

        .fa-muted { color: var(--muted); }
        .fa-code { font-family: "Geist Mono", ui-monospace, monospace; font-size: 12px; }
        .fa-empty { border: 1px dashed var(--control); border-radius: var(--radius-card); padding: 18px 20px;
                    color: var(--muted); font-size: 13px; background: var(--surface); }
        .fa-stats { display: flex; flex-wrap: wrap; gap: 4px 24px; font-size: 13px; color: var(--muted); }
        .fa-stats b { color: var(--text); font-weight: 500; }

        /* Past jobs list: one ruled row per run */
        .st-key-jobrows { gap: 0 !important; }
        .st-key-jobrows [data-testid="stHorizontalBlock"] { border-bottom: 1px solid var(--rule); padding: 10px 0; }
        .st-key-jobrows [data-testid="stHorizontalBlock"]:last-child { border-bottom: 0; }
        .st-key-jobrows [data-testid="stHorizontalBlock"]:first-child { border-bottom: 1px solid var(--border); padding: 0 0 6px; }
        .fa-job-head { font-size: 12px; color: var(--muted); }
        .fa-job-name { font-size: 14px; font-weight: 500; color: var(--text); }
        .fa-job-cell { font-size: 13px; color: var(--text); }
        .fa-job-name, .fa-job-cell, .fa-job-sub { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .fa-job-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
        .fa-job-head.n, .fa-job-cell.n, .fa-job-sub.n { text-align: right; }

        /* Sidebar */
        .fa-brand { display: flex; align-items: center; gap: 10px; padding: 4px 4px 0; }
        /* The logo block is a link home: an invisible button laid over it. */
        .st-key-brand { position: relative; }
        .st-key-brand_home { position: absolute; inset: 0; z-index: 1; }
        .st-key-brand_home div, .st-key-brand_home button { width: 100%; height: 100%; }
        .st-key-brand_home button { opacity: 0; cursor: pointer; }
        .st-key-brand:hover .fa-brand-name { text-decoration: underline; }
        .fa-brand-name { font-size: 14px; font-weight: 600; color: var(--text); line-height: 1.2; }
        .fa-brand-scope { font-size: 12px; color: var(--muted); }
        .fa-nav-group { font-size: 12px; color: var(--muted); margin: 28px 4px 8px; }
        .fa-nav-item { display: flex; justify-content: space-between; align-items: center; height: 32px; margin-bottom: 2px;
                       padding: 0 10px; border-radius: 6px; font-size: 14px; color: var(--muted); }
        .fa-nav-item.is-done { color: var(--text); }
        .fa-nav-item.is-active { background: #e4e7ec; color: var(--text); font-weight: 500; }
        .fa-spec > div { display: flex; justify-content: space-between; gap: 10px; font-size: 12px; padding: 5px 4px;
                         border-bottom: 1px solid #e4e7ec; }
        .fa-spec > div:last-child { border-bottom: 0; }
        .fa-spec > div > span:first-child { color: var(--muted); }
        .fa-spec > div > span:last-child { color: var(--text); text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] { padding: 1.25rem 1rem 3rem; }
            div[class*="st-key-card_"] { padding: 16px; }
            .fa-kpis { gap: 12px; }
            .fa-table { display: block; overflow-x: auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(max_entries=4, show_spinner=False)
def cached_job(job_id):
    return load_job(job_id)


def mean_score(job, key):
    values = [s.get(key) for s in (job.get("scores") or {}).values() if isinstance(s, dict)]
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) / len(values) if values else None


def run_time(job):
    try:
        return pd.Timestamp(job["created_at"]).strftime("%d %b %Y · %H:%M UTC")
    except (KeyError, ValueError, TypeError):
        return "—"


def signature(configuration):
    return hashlib.sha256(
        json.dumps(
            configuration,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def read_file(content, filename, encoding, delimiter, decimal, sheet):
    stream = io.BytesIO(content)
    suffix = filename.lower().rsplit(".", 1)[-1]

    if suffix == "csv":
        frame = pd.read_csv(
            stream,
            encoding=encoding,
            encoding_errors="strict",
            sep=delimiter,
            decimal=decimal,
            on_bad_lines="error",
            nrows=MAX_ROWS + 1,
        )
    elif suffix == "xlsx":
        frame = pd.read_excel(
            stream,
            sheet_name=sheet,
            engine="openpyxl",
            nrows=MAX_ROWS + 1,
        )
    else:
        frame = pd.read_parquet(stream)

    if frame.empty:
        raise ValueError("The selected table is empty.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Maximum input size is {MAX_ROWS:,} rows.")
    if not all(isinstance(c, str) for c in frame.columns):
        raise ValueError("Column headers must be text.")
    if frame.columns.duplicated().any():
        raise ValueError("Correct duplicate column names upstream.")

    return frame


# ---------------------------------------------------------------------------
# Widget state and saved setups
# ---------------------------------------------------------------------------

def seed(key, value, valid=None):
    """Give a widget its starting value once; drop a stale or invalid value first."""
    if key in st.session_state and valid is not None and not valid(st.session_state[key]):
        del st.session_state[key]
    st.session_state.setdefault(key, value)


def seed_list(key, value, options):
    options = list(options)
    current = st.session_state.get(key)
    if key in st.session_state:
        if isinstance(current, list):
            st.session_state[key] = [v for v in current if v in options]
        else:
            del st.session_state[key]
    st.session_state.setdefault(key, [v for v in value if v in options])


def one_of(options):
    options = list(options)
    return lambda value: value in options


def short_text(value):
    return isinstance(value, str) and len(value) <= 200


def number_in(low, high):
    return lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def is_flag(value):
    return isinstance(value, bool)


def date_list(value):
    if not isinstance(value, list):
        return []
    return sorted({v for v in value if isinstance(v, str) and DATE_PATTERN.match(v)})


def apply_setup(values, keys):
    """Load saved widget values; each widget re-validates its value through seed()."""
    for key in keys:
        value = values.get(key)
        if isinstance(value, (str, bool, int, float, list)):
            if key in ("opening", "closing") and not isinstance(value, bool) and isinstance(value, (int, float)):
                value = float(value)
            st.session_state[key] = value


def saved_target_keys(values):
    return [k for k in values if isinstance(k, str) and k.startswith(TARGET_PREFIXES)]


def current_setup(targets):
    values = {k: st.session_state[k] for k in IMPORT_KEYS + SETUP_KEYS if k in st.session_state}
    for target in targets:
        for prefix in TARGET_PREFIXES:
            if prefix + target in st.session_state:
                values[prefix + target] = st.session_state[prefix + target]
    values["closed_dates"] = list(st.session_state.get("extra_closed", []))
    values["ignored_zero_days"] = list(st.session_state.get("ignored_zero_days", []))
    return values


def remember_setup(filename, columns, targets):
    try:
        save_setup(filename, columns, current_setup(targets))
    except (OSError, ValueError, TypeError) as exc:
        st.caption(f"Could not save this setup for next time: {exc}")


def set_closed_dates(dates):
    dates = date_list(list(dates))
    st.session_state["extra_closed"] = dates
    st.session_state["closed_dates_widget"] = dates


def mark_closed(dates):
    set_closed_dates(list(st.session_state.get("extra_closed", [])) + list(dates))
    st.session_state["reprepare"] = True


def keep_zero_days(dates):
    st.session_state["ignored_zero_days"] = date_list(list(st.session_state.get("ignored_zero_days", [])) + list(dates))


def sync_closed_dates():
    st.session_state["extra_closed"] = date_list(st.session_state.get("closed_dates_widget", []))


def forget_setup(filename):
    delete_setup(filename)
    st.session_state.pop("setup_loaded", None)


# ---------------------------------------------------------------------------
# Shell
# ---------------------------------------------------------------------------

app_env = os.environ.get("APP_ENV", "Local").strip().capitalize()
device = os.environ.get("TIMESFM_DEVICE", "cpu")
model_path = os.environ.get("TIMESFM_MODEL_PATH", "/models/google--timesfm-3.0-pytorch")

step_states = {1: "active"}
run_spec = {}
page = st.session_state.setdefault("page", "home")


def reset_dashboard_state():
    """Dashboard widgets hold values tied to one run; drop them when switching runs."""
    for key in ("dash_target", "layer_window", "layer_dates"):
        st.session_state.pop(key, None)


def go_to(target_page):
    if "job" in (target_page, st.session_state.get("page")):
        reset_dashboard_state()
    st.session_state["page"] = target_page


def open_job(job_id):
    st.session_state["job_id"] = job_id
    go_to("job")


def remove_job(job_id):
    delete_job(job_id)
    cached_job.clear()


def render_sidebar():
    if page in ("home", "job"):
        return  # The home page and saved forecasts have no workflow to show.
    with st.sidebar:
        with st.container(key="brand"):
            st.markdown(
                f'<div class="fa-brand">{PRODUCT_MARK}<div>'
                f'<div class="fa-brand-name">Forecast Studio</div>'
                f'<div class="fa-brand-scope">{esc(app_env)} · TimesFM 3.0 · {esc(device.upper())}</div>'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            st.button("Home", key="brand_home", on_click=go_to, args=("home",))

        rows = []
        for number, label in STEPS:
            state = step_states.get(number, "pending")
            badge = {
                "done": pill("Done", "positive"),
                "warn": pill("Check", "warning"),
                "active": pill("Now", "neutral"),
            }.get(state, "")
            css = {"done": "is-done", "active": "is-active", "warn": "is-active"}.get(state, "")
            rows.append(f'<div class="fa-nav-item {css}"><span>{number}. {esc(label)}</span>{badge}</div>')
        st.markdown('<div class="fa-nav-group">Workflow</div>' + "".join(rows), unsafe_allow_html=True)

        if run_spec:
            st.markdown(
                '<div class="fa-nav-group">This run</div><div class="fa-spec">'
                + "".join(f"<div><span>{esc(k)}</span><span>{esc(v)}</span></div>" for k, v in run_spec.items())
                + "</div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="fa-nav-group">Help</div>', unsafe_allow_html=True)
        with st.popover("Workflow guide", width="stretch"):
            st.markdown(
                "1. **Upload** one CSV, XLSX or Parquet file for one queue or service line.\n"
                "2. **Columns**: pick the timestamp, the target columns and the native interval.\n"
                "3. **Calendar**: set open hours, public holidays and the missing-value policy.\n"
                "4. **Prepared history**: check expected, observed, missing and filled slots.\n"
                "5. **Forecast run**: choose the horizon; context length is chosen by validation MAE.\n\n"
                "Results open on their own page. Use **Reconfigure** to come back, change settings and run again, "
                "or **Home** (or the logo) to see past forecasts."
            )
        with st.popover("Data dictionary", width="stretch"):
            st.markdown(
                "- **Operating slot**: an interval in which the operation is open.\n"
                "- **Prepared history**: the series on the operating grid with approved fills.\n"
                "- **Context**: the past slots fed to TimesFM, chosen by validation MAE.\n"
                f"- **Holdout**: the latest 20% of slots, at most {MAX_FORECAST_HORIZON:,}, never seen during selection.\n"
                "- **Average target**: mean observed value over the scored holdout slots.\n"
                "- **Error %**: total absolute error divided by total actual volume (WAPE).\n"
                "- **Precision %**: 100 − Error %, floored at 0.\n"
                "- **MAE**: mean absolute miss per slot, in target units.\n"
                "- **RMSE**: root-mean-square error; weighs spikes more.\n"
                "- **Min / max predictions**: the 10th and 90th percentile forecasts (an 80% prediction interval).\n"
                "- **Days around holidays**: bridge days and the working days just before and after a holiday. "
                "Their effect is learned from history and applied to the forecast.\n"
                "- **Extra closed days**: open days you marked closed (outages, local closures); forecast as 0 and never scored."
            )
        st.caption(f"App {APP_VERSION}")


def halt():
    if st.session_state.get("page") == "results":
        # Something upstream no longer holds: show the setup page with the reason.
        st.session_state["page"] = "setup"
        st.rerun()
    render_sidebar()
    st.stop()


def step_head(slot, number, title, sub=None, status=None):
    sub_html = f'<div class="fa-card-sub">{sub}</div>' if sub else ""
    meta_html = f'<div class="fa-card-meta">{status}</div>' if status else ""
    slot.markdown(
        f'<div class="fa-card-head"><div class="fa-step-head"><span class="fa-step-n">{number:02d}</span>'
        f'<div><div class="fa-card-title">{esc(title)}</div>{sub_html}</div></div>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_home():
    big_mark = PRODUCT_MARK.replace('width="22" height="22"', 'width="104" height="104"', 1)
    st.markdown(
        f'<div class="fa-hero"><div class="fa-hero-mark">{big_mark}</div>'
        f'<div class="fa-hero-name">Forecast Studio</div>'
        f'<div class="fa-hero-line">Upload a queue\'s history, set its operating calendar, and get a forecast '
        f"scored against the data it never saw.</div>"
        f'<div class="fa-hero-scope">{esc(app_env)} · TimesFM 3.0 · {esc(device.upper())}</div></div>',
        unsafe_allow_html=True,
    )
    _, middle, _ = st.columns([2, 1, 2])
    middle.button(
        "New forecast", type="primary", width="stretch", on_click=go_to, args=("setup",), key="home_new",
    )
    try:
        jobs = list_jobs()
    except OSError as exc:
        st.error(f"Cannot read saved forecasts: {exc}")
        return

    if not jobs:
        st.markdown(
            '<div class="fa-hero-note">Each finished forecast is saved here, so you can open it again later.</div>',
            unsafe_allow_html=True,
        )
        return

    with st.container(key="card_jobs"):
        card_head(
            "Past forecasts",
            sub="Every finished run is kept with its results and archive. Precision is scored on each run's holdout.",
            meta=f"{len(jobs):,} saved",
        )
        widths = [2.8, 0.9, 1.0, 1.2, 1.6, 0.8, 0.9]
        with st.container(key="jobrows"):
            labels = [("File and targets", False), ("Interval", False), ("Horizon", True),
                      ("Avg precision", True), ("Run on", False), ("", False), ("", False)]
            for col, (label, numeric) in zip(st.columns(widths, vertical_alignment="center"), labels):
                col.markdown(f'<div class="fa-job-head{" n" if numeric else ""}">{label}&nbsp;</div>', unsafe_allow_html=True)

            for job in jobs[:JOBS_SHOWN]:
                job_id = job["id"]
                targets = [str(t) for t in job.get("targets") or []]
                precision = mean_score(job, "precision")
                baseline = mean_score(job, "baseline_precision")
                cols = st.columns(widths, vertical_alignment="center")
                cols[0].markdown(
                    f'<div class="fa-job-name" title="{esc(job.get("filename", ""))}">{esc(job.get("filename", ""))}</div>'
                    f'<div class="fa-job-sub" title="{esc(", ".join(targets))}">'
                    f'{len(targets)} target{"s" if len(targets) != 1 else ""} · {esc(", ".join(targets))}</div>',
                    unsafe_allow_html=True,
                )
                cols[1].markdown(f'<div class="fa-job-cell">{esc(job.get("frequency", "—"))}</div>', unsafe_allow_html=True)
                cols[2].markdown(
                    f'<div class="fa-job-cell n">{fmt(job.get("horizon"), 0)}</div><div class="fa-job-sub n">slots</div>',
                    unsafe_allow_html=True,
                )
                cols[3].markdown(
                    f'<div class="fa-job-cell n">{fmt(precision, 1)}%</div>'
                    f'<div class="fa-job-sub n">baseline {fmt(baseline, 1)}%</div>',
                    unsafe_allow_html=True,
                )
                cols[4].markdown(f'<div class="fa-job-cell">{esc(run_time(job))}</div>', unsafe_allow_html=True)
                cols[5].button("Open", key=f"open_{job_id}", width="stretch", on_click=open_job, args=(job_id,))
                with cols[6].popover("Delete", width="stretch"):
                    st.markdown("Delete this forecast and its archive? This cannot be undone.")
                    st.button(
                        "Delete forecast", key=f"delete_{job_id}", type="primary",
                        on_click=remove_job, args=(job_id,),
                    )
        if len(jobs) > JOBS_SHOWN:
            st.caption(f"Showing the latest {JOBS_SHOWN} of {len(jobs):,} saved forecasts.")


def render_job():
    back_col.button("← All forecasts", width="stretch", on_click=go_to, args=("home",), key="job_back")
    job_id = st.session_state.get("job_id")
    try:
        job = cached_job(job_id)
        archive = download_job_archive(job_id)
    except (OSError, ValueError) as exc:
        st.markdown(
            f'<div class="fa-empty">This forecast cannot be opened: {esc(exc)}</div>',
            unsafe_allow_html=True,
        )
        return

    meta, tables = job["meta"], job["tables"]
    targets = [str(t) for t in meta["targets"]]
    action_col.download_button(
        "Download run archive", data=archive, file_name=f"forecast-{job_id}.zip",
        mime="application/zip", type="primary", width="stretch", key="job_download",
    )
    title_slot.markdown(f'<h1 class="fa-h1">{esc(meta.get("filename", "Saved forecast"))}</h1>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="fa-stats"><span>Run on <b>{esc(run_time(meta))}</b></span>'
        f'<span><b>{len(targets)}</b> target{"s" if len(targets) != 1 else ""}</span>'
        f'<span>Interval <b>{esc(meta.get("frequency", "—"))}</b></span>'
        f'<span>Horizon <b>{fmt(meta.get("horizon"), 0)}</b> slots</span>'
        f'<span>History <b>{esc(str(meta.get("history_start", ""))[:10])}</b> to '
        f'<b>{esc(str(meta.get("history_end", ""))[:10])}</b></span></div>',
        unsafe_allow_html=True,
    )
    result = {
        name: tables.get(name)
        for name in ("test", "future", "metrics", "selection_summary", "selection_candidates",
                     "validation_folds", "day_effects")
    }
    result.update(closed=job["closed"], cutoff=meta["cutoff"], capacity=meta["capacity"])
    render_dashboard(
        result=result,
        history=tables["history"],
        prepared=tables["prepared"],
        quality=tables["quality"],
        targets=targets,
        settings=meta["settings"],
        finding_slot=finding_slot,
    )


PAGE_TITLES = {
    "setup": "Forecast workbench",
    "results": "Forecast results",
    "job": "Saved forecast",
}

inject_css(page)

title_col, home_col, back_col, action_col = st.columns([5, 1, 1.2, 1.5], vertical_alignment="bottom")
title_slot = title_col.empty()
finding_slot = title_col.empty()
if page != "home":
    title_slot.markdown(
        f'<h1 class="fa-h1">{PAGE_TITLES.get(page, "Forecast workbench")}</h1>',
        unsafe_allow_html=True,
    )
    finding_slot.markdown(
        '<p class="fa-finding">Upload a queue\'s history, set its operating hours, then generate the forecast. '
        "Results open on their own page.</p>",
        unsafe_allow_html=True,
    )
results_slot = st.container() if page == "results" else None
if page == "home":
    render_home()
elif page == "job":
    render_job()
elif page == "setup":
    back_col.button("← Home", width="stretch", on_click=go_to, args=("home",), key="setup_home")
setup_page = st.container(key="page_setup")

setup_page.markdown('<div class="fa-section">Data and settings</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 1. Upload
# ---------------------------------------------------------------------------

with setup_page, st.container(key="card_upload"):
    head = st.empty()
    step_head(head, 1, "Upload history", "One file, one queue: a timestamp column and one or more numeric targets.")
    upload = st.file_uploader(
        "CSV, XLSX or Parquet, up to 50 MiB and 200,000 rows",
        type=["csv", "xlsx", "parquet"],
        accept_multiple_files=False,
    )
    if upload is None:
        halt()

    content = upload.getvalue()
    if len(content) > MAX_FILE_BYTES:
        step_states[1] = "warn"
        step_head(head, 1, "Upload history", status=pill("Too large", "negative"))
        st.error("The file exceeds 50 MiB. Keep recent history, drop unused columns, or export as Parquet.")
        halt()

    suffix = upload.name.lower().rsplit(".", 1)[-1]
    encoding, delimiter, decimal, sheet = "utf-8-sig", ",", ".", None

    # A new file picks up the setup saved for it (import settings first, the rest once read).
    file_sha = hashlib.sha256(content).hexdigest()
    new_file = st.session_state.get("setup_file") != file_sha
    saved = None
    if st.session_state.get("setup_import_for") != file_sha:
        # Once per file, so the import settings stay editable if the file cannot be read.
        st.session_state["setup_import_for"] = file_sha
        try:
            saved = find_setup(upload.name)
        except OSError:
            saved = None
        if saved:
            apply_setup(saved["values"], IMPORT_KEYS)

    with st.expander("Import settings", expanded=False):
        if suffix == "csv":
            a, b, c = st.columns(3)
            seed("imp_encoding", ENCODINGS[0], one_of(ENCODINGS))
            seed("imp_delimiter", "Comma", one_of(DELIMITERS))
            seed("imp_decimal", ".", one_of([".", ","]))
            encoding = a.selectbox("Encoding", ENCODINGS, key="imp_encoding")
            delimiter_label = b.selectbox("Delimiter", list(DELIMITERS), key="imp_delimiter")
            delimiter = DELIMITERS[delimiter_label]
            decimal = c.selectbox("Decimal separator", [".", ","], key="imp_decimal")
        elif suffix == "xlsx":
            try:
                with pd.ExcelFile(io.BytesIO(content), engine="openpyxl") as book:
                    seed("imp_sheet", book.sheet_names[0], one_of(book.sheet_names))
                    sheet = st.selectbox("Worksheet", book.sheet_names, key="imp_sheet")
            except Exception as exc:
                step_states[1] = "warn"
                st.error(f"Cannot read the workbook: {exc}. Check that it is a valid, unencrypted .xlsx file.")
                halt()
        else:
            st.caption("Parquet keeps column types and encoding; nothing to set.")

    try:
        frame = read_file(content, upload.name, encoding, delimiter, decimal, sheet)
    except Exception as exc:
        step_states[1] = "warn"
        step_head(head, 1, "Upload history", status=pill("Cannot read", "negative"))
        st.error(
            f"Cannot read the file: {exc}\n\n"
            "Open Import settings to change the delimiter or encoding. Headers must be unique text "
            "and the file at most 200,000 rows."
        )
        halt()

    step_head(head, 1, "Upload history", status=pill("Loaded", "positive"))
    st.markdown(
        f'<div class="fa-stats"><span><b>{len(frame):,}</b> rows</span><span><b>{len(frame.columns)}</b> columns</span>'
        f'<span><b>{len(content) / 1024:,.1f}</b> KiB</span><span>.{esc(suffix)}</span></div>',
        unsafe_allow_html=True,
    )

    if new_file:
        st.session_state["setup_file"] = file_sha
        try:
            saved = find_setup(upload.name, list(frame.columns))
        except OSError:
            saved = None
        if saved:
            values = saved["values"]
            apply_setup(values, SETUP_KEYS + saved_target_keys(values))
            set_closed_dates(date_list(values.get("closed_dates")))
            st.session_state["ignored_zero_days"] = date_list(values.get("ignored_zero_days"))
            st.session_state["setup_loaded"] = saved.get("saved_at", "")
            st.session_state["reprepare"] = True
        else:
            st.session_state.pop("setup_loaded", None)

    if "setup_loaded" in st.session_state:
        saved_at = pd.Timestamp(st.session_state["setup_loaded"]) if st.session_state["setup_loaded"] else None
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(
                "Saved setup applied" + (f" (saved {saved_at:%d %b %Y %H:%M} UTC)" if saved_at is not None else "")
                + ": columns, calendar and options are as you left them, and the history is prepared again."
            )
            st.button("Forget saved setup", key="forget_setup", on_click=forget_setup, args=(upload.name,))

step_states[1] = "done"
step_states[2] = "active"
run_spec["Dataset"] = upload.name
run_spec["Rows"] = f"{len(frame):,}"


# ---------------------------------------------------------------------------
# 2. Columns and timescale
# ---------------------------------------------------------------------------

with setup_page, st.container(key="card_schema"):
    head = st.empty()
    step_head(head, 2, "Columns and timescale", "Pick the timestamp, the series to forecast and the native interval.")

    columns = list(frame.columns)
    suggested_ts = suggest_time_column(frame)
    a, b = st.columns([1, 2])
    seed("time_column", suggested_ts if suggested_ts in columns else columns[0], one_of(columns))
    time_column = a.selectbox("Timestamp column", columns, key="time_column")
    target_options = [c for c in columns if c != time_column]
    suggested_targets = numeric_candidates(frame, excluded=(time_column,))
    default_targets = suggested_targets[:1] if suggested_targets else target_options[:1]
    seed_list("targets", default_targets, target_options)
    targets = b.multiselect("Target columns", target_options, key="targets")

    a, b, c = st.columns(3)
    seed("date_format", "", short_text)
    seed("timezone", "UTC", short_text)
    seed("frequency", "30min", one_of(FREQUENCIES))
    date_format = a.text_input("Date format (optional)", placeholder="%d/%m/%y %H:%M", key="date_format")
    timezone = b.text_input("Timezone", key="timezone").strip()
    frequency = c.selectbox("Native interval", FREQUENCIES, key="frequency")

    if not targets:
        step_head(head, 2, "Columns and timescale", status=pill("Pick a target", "warning"))
        st.info("Select at least one numeric target column to continue.")
        halt()

    if not timezone:
        step_states[2] = "warn"
        step_head(head, 2, "Columns and timescale", status=pill("Timezone missing", "warning"))
        st.info("Enter the timezone of the timestamps, such as Europe/Paris or UTC.")
        halt()

    try:
        inspection = inspect_data(frame, time_column, timezone, date_format)
    except Exception as exc:
        step_states[2] = "warn"
        step_head(head, 2, "Columns and timescale", status=pill("Timestamps failed", "negative"))
        st.error(
            f"Timestamps could not be parsed: {exc}. Give an explicit format such as %d/%m/%Y %H:%M "
            "or a valid IANA timezone such as Europe/Paris."
        )
        halt()

    dup_count = inspection["duplicate_count"]
    inferred_freq = inspection["inferred_frequency"]
    start_timestamp = pd.Timestamp(inspection["start"])
    end_timestamp = pd.Timestamp(inspection["end"])

    checks = [pill("Timestamps parsed", "positive")]
    checks.append(
        pill("0 duplicate timestamps", "positive")
        if dup_count == 0
        else pill(f"{dup_count:,} duplicate timestamps", "negative")
    )
    if inferred_freq:
        checks.append(pill(f"Detected interval {inferred_freq}", "neutral"))
    checks.append(
        pill(f"{start_timestamp:%d %b %Y} → {end_timestamp:%d %b %Y}", "neutral")
    )
    st.markdown(f'<div class="fa-pills">{"".join(checks)}</div>', unsafe_allow_html=True)
    if inferred_freq and inferred_freq != frequency:
        st.warning(f"The timestamps look like a {inferred_freq} interval, but {frequency} is selected.")

    with st.expander("First 10 rows", expanded=False):
        st.dataframe(frame[[time_column, *targets]].head(10), width="stretch", hide_index=True)

    step_head(
        head, 2, "Columns and timescale",
        status=pill("Ready", "positive") if dup_count == 0 else pill("Duplicates", "warning"),
    )

step_states[2] = "done" if dup_count == 0 else "warn"
step_states[3] = "active"
run_spec["Targets"] = ", ".join(targets)
run_spec["Interval"] = f"{frequency} · {timezone}"


# ---------------------------------------------------------------------------
# 3. Operating calendar and missing-value rules
# ---------------------------------------------------------------------------

day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
policy_labels = {
    "reject": "Do not fill (reject gaps)",
    "ffill": "Previous value (up to 3 gaps)",
    "median": "Median of the context",
    "zero": "Zero (missing means none)",
}
target_types = {
    "count": "Count (calls, events)",
    "nonnegative": "Nonnegative measure",
    "continuous": "Continuous (can be negative)",
}

with setup_page, st.container(key="card_calendar"):
    head = st.empty()
    step_head(head, 3, "Operating calendar", "Open hours, holiday closures and how gaps in the history are handled.")

    left, right = st.columns(2, gap="large")
    with left:
        seed_list("weekdays", list(range(7)), range(7))
        weekdays = st.multiselect(
            "Open weekdays",
            list(range(7)),
            format_func=lambda value: day_names[value],
            key="weekdays",
        )
        h1, h2 = st.columns(2)
        seed("opening", 0.0, number_in(0.0, 23.5))
        seed("closing", 24.0, number_in(0.5, 24.0))
        opening = h1.slider("Opens at (hour)", min_value=0.0, max_value=23.5, step=0.5, key="opening")
        closing = h2.slider("Closes at (hour, exclusive)", min_value=0.5, max_value=24.0, step=0.5, key="closing")
    with right:
        h1, h2 = st.columns(2)
        seed("country", "", short_text)
        seed("subdivision", "", short_text)
        seed("close_holidays", False, is_flag)
        seed("holiday_effects", True, is_flag)
        country = h1.text_input("Holiday country (optional)", placeholder="FR, US, GB", key="country").strip().upper()
        subdivision = h2.text_input("Region (optional)", key="subdivision").strip()
        close_holidays = st.toggle("Closed on public holidays", key="close_holidays")
        holiday_effects = st.toggle(
            "Adjust days around holidays",
            key="holiday_effects",
            disabled=not country,
            help="Learns from history how bridge days and the days before and after a holiday differ from "
            "a normal week, and scales the forecast on those days. Needs a holiday country.",
        ) and bool(country)
        extra_closed = date_list(st.session_state.get("extra_closed", []))
        if extra_closed:
            seed_list("closed_dates_widget", extra_closed, extra_closed)
            st.multiselect(
                "Extra closed days",
                extra_closed,
                key="closed_dates_widget",
                on_change=sync_closed_dates,
                help="Days marked closed from the prepared history check. Remove a day to treat it as open again.",
            )

    st.markdown(
        '<div class="fa-card-sub" style="margin:14px 0 6px">Target rules</div>',
        unsafe_allow_html=True,
    )
    settings = {}
    any_zero_fill = False
    for target in targets:
        a, b, c, d = st.columns([1.2, 1.4, 1, 1.6])
        a.text_input("Target", value=target, disabled=True, key=f"name_{target}")
        seed(
            f"kind_{target}",
            "count" if "appel" in target.lower() or "call" in target.lower() else "continuous",
            one_of(target_types),
        )
        kind = b.selectbox(
            "Target type",
            list(target_types),
            format_func=target_types.get,
            key=f"kind_{target}",
        )
        seed(f"unit_{target}", "calls" if kind == "count" else target, short_text)
        unit = c.text_input("Unit", key=f"unit_{target}").strip() or target
        seed(f"fill_{target}", "reject", one_of(policy_labels))
        filling = d.selectbox(
            "Missing values",
            list(policy_labels),
            format_func=policy_labels.get,
            key=f"fill_{target}",
        )
        any_zero_fill = any_zero_fill or filling == "zero"
        settings[target] = {
            "kind": kind,
            "unit": unit,
            "policy": filling,
            "nonnegative": kind in ("count", "nonnegative"),
        }

    if any_zero_fill:
        st.warning(
            "Zero fill tells the model that nothing happened in those slots. Use it only when a missing row "
            "means zero activity, not an outage or a gap in the export."
        )

    calendar = {
        "weekdays": list(weekdays),
        "open_hour": opening,
        "close_hour": closing,
        "country": country,
        "subdivision": subdivision,
        "close_holidays": close_holidays,
        "closed_dates": list(extra_closed),
    }
    compressed = (
        set(weekdays) != set(range(7))
        or opening != 0
        or closing != 24
    )
    timeline_confirmed = True
    if compressed:
        st.info(
            "Closed hours and weekdays are removed from the grid, so the last open slot of one day "
            "is followed directly by the first open slot of the next."
        )
        timeline_confirmed = st.checkbox("I accept this operating-slot timeline.", key="timeline_ok")
    if close_holidays:
        st.caption(
            "Public holidays stay on the timeline as closed slots, so the weekly pattern keeps its length. "
            "They are forecast as 0 and never scored."
        )

    preparation_config = {
        "app_version": APP_VERSION,
        "input_sha256": hashlib.sha256(content).hexdigest(),
        "filename": upload.name,
        "reader": {
            "encoding": encoding,
            "delimiter": delimiter,
            "decimal": decimal,
            "sheet": sheet,
        },
        "time_column": time_column,
        "date_format": date_format,
        "timezone": timezone,
        "frequency": frequency,
        "targets": settings,
        "calendar": calendar,
        "timeline": "operating_slots" if compressed else "regular_grid",
    }
    prep_key = signature(preparation_config)
    prep = st.session_state.get("auto_preparation")
    prepared_now = bool(prep) and prep["signature"] == prep_key

    clicked = st.button(
        "Prepare again" if prepared_now else "Prepare time series",
        type="secondary" if prepared_now else "primary",
        disabled=not timeline_confirmed,
        key="prepare_button",
    )
    # A loaded setup or newly closed days prepare the history again without a click.
    automatic = st.session_state.pop("reprepare", False) and not prepared_now and timeline_confirmed
    if clicked or automatic:
        st.session_state.pop("auto_preparation", None)
        st.session_state.pop("auto_forecast", None)

        try:
            st.session_state["auto_preparation"] = {
                "signature": prep_key,
                **prepare_series(
                    frame=frame,
                    time_column=time_column,
                    targets=targets,
                    date_format=date_format,
                    timezone=timezone,
                    frequency=frequency,
                    calendar=calendar,
                    settings=settings,
                ),
            }
            remember_setup(upload.name, frame.columns, targets)

        except Exception as exc:
            st.error(f"Preparation failed: {exc}")

    prep = st.session_state.get("auto_preparation")
    if not prep or prep["signature"] != prep_key:
        step_head(head, 3, "Operating calendar", status=pill("Not prepared", "neutral"))
        halt()
    step_head(head, 3, "Operating calendar", status=pill("Prepared", "positive"))
    if prep.get("closed_rows"):
        st.caption(
            f"{prep['closed_rows']:,} rows on closed weekdays or hours had only zero or empty values; "
            "they are left out of the model timeline and shown as 0."
        )
    if prep.get("closed_holidays"):
        st.caption(f"{prep['closed_holidays']:,} holiday and extra closed-day slots are marked closed.")

step_states[3] = "done"
step_states[4] = "done"
step_states[5] = "active"
run_spec["Hours"] = f"{opening:g}h–{closing:g}h, {len(weekdays)} days"
run_spec["Holidays"] = f"{country} closed" if (close_holidays and country) else "Open"

history = prep["history"]
prepared = prep["prepared"]
quality = prep["quality"]
summary_df = prep["summary"]


# ---------------------------------------------------------------------------
# 4. Prepared history
# ---------------------------------------------------------------------------

with setup_page, st.container(key="card_preview"):
    head = st.empty()
    preview_target = targets[0]
    if len(targets) > 1:
        preview_target = st.selectbox("Target", targets, key="preview_target_select")
    row = summary_df.loc[summary_df["target"].eq(preview_target)].iloc[0]
    expected_slots = int(row["expected_slots"])
    observed_vals = int(row["observed_values"])
    missing_vals = int(row["missing_values"])
    filled_vals = int(row["filled_values"])
    coverage = 100.0 * observed_vals / max(1, expected_slots)
    step_head(
        head, 4, "Prepared history",
        f"The series TimesFM will see for {esc(preview_target)}, on the operating grid.",
        status=pill(f"{coverage:.1f}% observed", "positive" if missing_vals == 0 else "neutral"),
    )

    render_kpi_strip([
        {"label": "Operating slots", "value": f"{expected_slots:,}", "sub": f"{esc(frequency)} grid"},
        {"label": "Observed", "value": f"{observed_vals:,}", "sub": f"{coverage:.1f}% of slots"},
        {"label": "Missing", "value": f"{missing_vals:,}", "sub": "Open slots with no row"},
        {"label": "Filled", "value": f"{filled_vals:,}", "sub": esc(policy_labels[settings[preview_target]["policy"]])},
    ])

    observed_series = history[preview_target]
    prepared_series = prepared[preview_target]
    filled_mask = observed_series.isna() & prepared_series.notna() & ~quality["closed"]
    preview_unit = settings[preview_target]["unit"]

    preview = go.Figure()
    preview.add_trace(go.Scatter(
        x=prepared_series.index, y=prepared_series.to_numpy(), mode="lines", name="Prepared history",
        line=dict(color=COLOR_PREPARED, width=1.4),
        hovertemplate=f"Prepared: %{{y:,.2f}} {preview_unit}<extra></extra>",
    ))
    preview.add_trace(go.Scatter(
        x=observed_series.index, y=observed_series.to_numpy(), mode="markers", name="Observed actuals",
        marker=dict(color=COLOR_ACTUAL, size=3.5),
        hovertemplate=f"Observed: %{{y:,.2f}} {preview_unit}<extra></extra>",
    ))
    if filled_mask.any():
        preview.add_trace(go.Scatter(
            x=prepared_series.index[filled_mask], y=prepared_series.loc[filled_mask].to_numpy(),
            mode="markers", name="Filled values",
            marker=dict(color=COLOR_FILLED, symbol="x-thin", size=7, line=dict(width=1.5, color=COLOR_FILLED)),
            hovertemplate=f"Filled: %{{y:,.2f}} {preview_unit}<extra></extra>",
        ))
    style_figure(preview, height=300)
    preview.update_yaxes(nticks=5, title_text=preview_unit)
    if settings[preview_target]["nonnegative"]:
        preview.update_yaxes(rangemode="tozero")

    chart_col, ledger_col = st.columns([2, 1], gap="large")
    if page == "setup":
        # Not drawn while hidden: a chart mounted inside a hidden block keeps a zero width.
        chart_col.plotly_chart(preview, width="stretch", config={"displaylogo": False})
    with ledger_col:
        st.markdown('<div class="fa-card-sub" style="margin:8px 0 4px">All targets</div>', unsafe_allow_html=True)
        render_html_ledger(
            columns=[
                {"key": "target", "label": "Target"},
                {"key": "expected", "label": "Slots", "numeric": True},
                {"key": "observed", "label": "Observed", "numeric": True},
                {"key": "filled", "label": "Filled", "numeric": True},
            ],
            rows=[
                {
                    "target": esc(r["target"]),
                    "expected": f'{int(r["expected_slots"]):,}',
                    "observed": f'{int(r["observed_values"]):,}',
                    "filled": f'{int(r["filled_values"]):,}' if int(r["filled_values"]) else '<span class="fa-muted">0</span>',
                }
                for _, r in summary_df.iterrows()
            ],
        )
        st.download_button(
            "Download prepared history (.csv)",
            data=prepared.reset_index().to_csv(index=False).encode("utf-8"),
            file_name="history_prepared_preview.csv",
            mime="text/csv",
            width="stretch",
        )

    zero_days = prep.get("zero_days")
    if zero_days is not None and not zero_days.empty:
        ignored = set(st.session_state.get("ignored_zero_days", []))
        zero_days = zero_days.loc[~zero_days["date"].astype(str).isin(ignored)]
        holiday_zeros = zero_days.loc[zero_days["holiday"].ne("")]
        other_zeros = zero_days.loc[zero_days["holiday"].eq("")]
        if not holiday_zeros.empty:
            names = ", ".join(f"{r.date:%d %b %Y} ({r.holiday})" for r in holiday_zeros.head(4).itertuples())
            more = f" and {len(holiday_zeros) - 4:,} more" if len(holiday_zeros) > 4 else ""
            st.warning(
                f"{len(holiday_zeros):,} public holidays have no activity: {names}{more}. "
                "Turn on **Closed on public holidays** in step 3 so they are forecast as closed."
            )
        if not other_zeros.empty:
            st.warning(
                f"{len(other_zeros):,} open days have no activity although the same weekday usually does. "
                "They may be outages, local closures or regional holidays. Left as they are, the model "
                "learns them as real low demand. If they are public holidays, set the holiday country in step 3."
            )
            labels = {
                str(r.date): f"{r.weekday} {r.date:%d %b %Y} · usually {r.usual_total:,.0f}"
                for r in other_zeros.itertuples()
            }
            picked = st.multiselect(
                "Days to mark as closed", list(labels), default=list(labels),
                format_func=labels.get, key=f"zero_pick_{prep_key[:12]}",
            )
            with st.container(horizontal=True):
                st.button(
                    "Mark as closed and prepare again", type="primary", disabled=not picked,
                    on_click=mark_closed, args=(picked,), key="zero_mark",
                )
                st.button(
                    "Keep them as real zeros", on_click=keep_zero_days, args=(list(labels),), key="zero_keep",
                    help="Stop warning about these days for this file.",
                )


# ---------------------------------------------------------------------------
# 5. Forecast run
# ---------------------------------------------------------------------------

cutoff = prep["cutoff"]
test_length = prep["test_length"]
natural_test = prep["natural_test"]

with setup_page, st.container(key="card_run"):
    head = st.empty()
    step_head(
        head, 5, "Forecast run",
        "Context length is chosen automatically: candidates are scored by MAE on rolling validation folds "
        "inside the training slots, then the winner forecasts the holdout and the future.",
    )
    a, b = st.columns([1, 3], gap="large", vertical_alignment="bottom")
    seed("horizon", 48, number_in(1, MAX_FORECAST_HORIZON))
    if not isinstance(st.session_state["horizon"], int):
        st.session_state["horizon"] = int(st.session_state["horizon"])
    horizon = int(a.number_input("Slots to forecast", min_value=1, max_value=MAX_FORECAST_HORIZON, step=1, key="horizon"))
    with b:
        render_partition_strip(
            [
                ("Training", cutoff, SEG_POOL),
                ("Holdout", test_length, SEG_HOLDOUT),
                ("Forecast", horizon, SEG_FUTURE),
            ],
            note=(
                f"Holdout capped to the latest {test_length:,} slots (20% would be {natural_test:,}); "
                f"one TimesFM call forecasts at most {MAX_FORECAST_HORIZON:,} slots."
                if test_length < natural_test else None
            ),
        )

    run_config = {
        **preparation_config,
        "selection_version": SELECTION_VERSION,
        "selection_metric": "validation_MAE",
        "context_fraction": HOLDOUT_FRACTION,
        "future_slots": horizon,
        "test_slots": test_length,
        "holiday_effects": holiday_effects,
        "model_path": model_path,
        "device": device,
    }
    run_key = signature(run_config)
    result = st.session_state.get("auto_forecast")
    result_valid = bool(result) and result["signature"] == run_key

    approved = st.checkbox(
        "I have checked the prepared history and want to run the forecast.",
        key=f"approve_{run_key}",
        value=result_valid,
    )
    with st.container(horizontal=True):
        generate = st.button(
            "Run again" if result_valid else "Generate forecast",
            type="secondary" if result_valid else "primary",
            disabled=not approved,
            key="generate_button",
        )
        if result_valid:
            st.button("View results →", type="primary", on_click=go_to, args=("results",), key="view_results_run")
    status = st.empty()
    show_results = False

    if generate:
        st.session_state.pop("auto_forecast", None)
        try:
            status.info("Running forecast on the backend…")
            with st.spinner("TimesFM is selecting context and forecasting…"):
                result, save_error = run_forecast(
                    filename=upload.name,
                    signature=run_key,
                    history=history,
                    prepared=prepared,
                    quality=quality,
                    settings=settings,
                    frequency=frequency,
                    horizon=horizon,
                    configuration=run_config,
                )
            if save_error:
                st.session_state["job_save_error"] = save_error
            st.session_state["auto_forecast"] = result
            status.empty()
            remember_setup(upload.name, frame.columns, targets)
            result_valid = True
            show_results = True
        except Exception as exc:
            status.error(f"Forecast failed: {exc}")
            result_valid = False

    step_head(
        head, 5, "Forecast run",
        "Context length is chosen automatically: candidates are scored by MAE on rolling validation folds "
        "inside the training slots, then the winner forecasts the holdout and the future.",
        status=pill("Forecast ready", "positive") if result_valid else pill("Not run", "neutral"),
    )

if show_results:
    st.session_state["page"] = "results"
    st.rerun()

run_spec["Horizon"] = f"{horizon:,} slots"
run_spec["Holdout"] = f"{test_length:,} slots"

if not result_valid:
    halt()

result = st.session_state["auto_forecast"]
step_states[5] = "done"
render_sidebar()

if page != "results":
    if page == "setup":
        action_col.button(
            "View results →", type="primary", width="stretch",
            on_click=go_to, args=("results",), key="view_results_head",
        )
    st.stop()

home_col.button("Home", width="stretch", on_click=go_to, args=("home",), key="results_home")
back_col.button("← Reconfigure", width="stretch", on_click=go_to, args=("setup",), key="back_button")
action_col.download_button(
    "Download run archive",
    data=result["archive"],
    file_name="forecast-run.zip",
    mime="application/zip",
    type="primary",
    width="stretch",
)

with results_slot:
    if "job_save_error" in st.session_state:
        st.warning(f"This run could not be added to past forecasts: {st.session_state.pop('job_save_error')}")
    render_dashboard(
        result=result,
        history=history,
        prepared=prepared,
        quality=quality,
        targets=targets,
        settings=settings,
        finding_slot=finding_slot,
    )
