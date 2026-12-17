# ===========================================================
# app.py
# Purpose: Streamlit dashboard - the user-facing interface of the
# predictive maintenance system.
#
# Run this LAST, after preprocess.py and train_model.py have
# produced the required files in the "models/" folder.
#
# Launch with:  streamlit run app.py
# (Do NOT run with plain "python app.py" - Streamlit apps require the
# streamlit launcher to serve the web interface correctly.)
#
# Folder layout expected next to this file:
#   app.py
#   .streamlit/config.toml   (dark theme colours)
#   models/                  (files written by train_model.py)
#
# How the dashboard works:
#   1. The user enters 14 vehicle readings (or loads a demo vehicle).
#   2. The readings are assembled into a DataFrame in the exact column
#      order used during training, scaled with the SAME fitted scaler,
#      and passed to the trained Gradient Boosting model.
#   3. The page updates live: verdict + maintenance risk, four health
#      gauges, a chart of how unusual each reading is, and a status
#      tile for each vehicle system.
#
# IMPORTANT: only the verdict and risk come from the model. The gauge
# colour bands, the "how unusual" chart and the status tiles are simple
# descriptive statistics of healthy vehicles in the training data - they
# help a person understand the readings, they are not model outputs.
# ===========================================================

import re

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wear_index import (BAND_EDGES, BAND_NAMES, percentile_rank,
                        wear_band, wear_index)

st.set_page_config(
    page_title="Vehicle Health Monitor",
    page_icon="🚗",
    layout="wide"
)

# ---------------------------------------------------------
# Colours and fonts (kept in one place so the look is consistent)
# ---------------------------------------------------------
CYAN = "#22D3EE"      # accent colour
GREEN = "#22C55E"     # healthy / normal
AMBER = "#F59E0B"     # watch
RED = "#EF4444"       # attention / maintenance
INK = "#E6EDF7"       # main text
MUTED = "#8B9BB4"     # secondary text
TRACK = "#1B2740"     # empty part of rings and gauges
FONT = "Orbitron, Segoe UI, sans-serif"
# One colour per wear band (Low, Moderate, High, Very high)
WEAR_COLOURS = {"Low": GREEN, "Moderate": "#84CC16", "High": AMBER, "Very high": RED}

# ---------------------------------------------------------
# Custom styling
# ---------------------------------------------------------
# Plain CSS injected via st.markdown. Cards are Streamlit containers
# created with key="card_..."; Streamlit adds the class "st-key-card_..."
# to them, which is how the CSS below finds and styles them.
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&display=swap');

    /* Page background: dark navy with a soft glow in the top-left corner */
    .stApp {
        background: radial-gradient(1100px 520px at 8% -8%, #12304a 0%, #0A101C 58%);
    }
    .block-container { padding-top: 1.4rem; max-width: 1500px; }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    /* Card: the boxed panel used for every section */
    [class*="st-key-card"] {
        background: #101A2C;
        border: 1px solid rgba(34, 211, 238, 0.16);
        border-radius: 14px;
        padding: 1rem 1.2rem 0.9rem 1.2rem;
        box-shadow: 0 0 28px rgba(34, 211, 238, 0.05);
    }
    .card-title {
        color: #8B9BB4;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    /* Page header */
    .app-header {
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 1rem;
    }
    .app-title {
        font-family: Orbitron, 'Segoe UI', sans-serif;
        font-weight: 700; font-size: 1.7rem; letter-spacing: 0.08em;
        color: #E6EDF7;
    }
    .app-sub { color: #8B9BB4; font-size: 0.9rem; margin-top: 0.15rem; }
    .pill {
        border: 1px solid rgba(34, 211, 238, 0.35); color: #22D3EE;
        border-radius: 999px; padding: 0.3rem 0.9rem; font-size: 0.8rem;
        background: rgba(34, 211, 238, 0.07);
    }
    .dot {
        display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        background: #22C55E; margin-right: 0.45rem;
        box-shadow: 0 0 8px #22C55E;
    }

    /* Verdict panel */
    .verdict { display: flex; align-items: center; gap: 1rem; padding: 0.4rem 0; }
    .verdict-icon {
        width: 64px; height: 64px; border-radius: 16px; flex: none;
        display: flex; align-items: center; justify-content: center;
        font-size: 2rem;
    }
    .verdict-ok .verdict-icon  { background: rgba(34,197,94,.14);  box-shadow: 0 0 22px rgba(34,197,94,.25); }
    .verdict-bad .verdict-icon { background: rgba(239,68,68,.14);  box-shadow: 0 0 22px rgba(239,68,68,.28); }
    .verdict-label {
        font-family: Orbitron, 'Segoe UI', sans-serif;
        font-weight: 700; font-size: 1.45rem; letter-spacing: 0.04em;
    }
    .verdict-ok  .verdict-label { color: #22C55E; text-shadow: 0 0 18px rgba(34,197,94,.45); }
    .verdict-bad .verdict-label { color: #EF4444; text-shadow: 0 0 18px rgba(239,68,68,.5); }
    .verdict-unsure .verdict-icon  { background: rgba(245,158,11,.14); box-shadow: 0 0 22px rgba(245,158,11,.25); }
    .verdict-unsure .verdict-label { color: #F59E0B; text-shadow: 0 0 18px rgba(245,158,11,.4); }
    .verdict-sub { color: #8B9BB4; font-size: 0.9rem; margin-top: 0.3rem; line-height: 1.4; }
    .verdict-meta { color: #E6EDF7; font-size: 0.85rem; margin-top: 0.7rem; }
    .verdict-meta b { color: #22D3EE; }

    /* Gauge colour legend */
    .legend { color: #8B9BB4; font-size: 0.78rem; margin-top: 0.1rem; }
    .swatch {
        display: inline-block; width: 10px; height: 10px; border-radius: 2px;
        margin: 0 0.3rem 0 0.9rem; vertical-align: middle;
    }

    /* Vehicle-system status rows */
    .comp {
        display: flex; align-items: center; gap: 0.8rem;
        padding: 0.55rem 0.2rem; border-bottom: 1px solid #1E2B45;
    }
    .comp:last-child { border-bottom: none; }
    .comp-icon { font-size: 1.35rem; width: 2rem; text-align: center; }
    .comp-main { flex: 1; min-width: 0; }
    .comp-name { color: #E6EDF7; font-weight: 600; font-size: 0.92rem; }
    .comp-detail { color: #8B9BB4; font-size: 0.78rem; }
    .chip {
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
        padding: 0.2rem 0.65rem; border-radius: 999px; text-transform: uppercase;
    }
    .chip-na   { color: #8B9BB4; background: rgba(139,155,180,.15); }
    .chip-ok   { color: #22C55E; background: rgba(34,197,94,.13); }
    .chip-warn { color: #F59E0B; background: rgba(245,158,11,.14); }
    .chip-bad  { color: #EF4444; background: rgba(239,68,68,.14); }

    /* Buttons (demo vehicles) */
    div.stButton > button {
        background: transparent; color: #22D3EE; width: 100%;
        border: 1px solid rgba(34, 211, 238, 0.4); border-radius: 8px;
        font-weight: 600; font-size: 0.85rem; padding: 0.35rem 0.5rem;
        transition: all 0.15s ease;
    }
    div.stButton > button:hover {
        background: rgba(34, 211, 238, 0.12); color: #E6EDF7;
        border-color: #22D3EE; box-shadow: 0 0 14px rgba(34, 211, 238, 0.25);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] { font-size: 0.85rem; padding: 0.4rem 0.7rem; }

    .help-text { color: #8B9BB4; font-size: 0.85rem; line-height: 1.6; }
    .help-text b { color: #22D3EE; }

    .footer-caption {
        text-align: center; color: #6B7A94; font-size: 0.78rem;
        padding-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load model, scaler, feature order, and reference statistics
# ---------------------------------------------------------
# All of these files were produced by train_model.py and must exist in
# the "models/" folder before this app will run.
#   gradient_boosting.pkl : the model used for the verdict (change the
#                           file name here to try another model)
#   feature_ranges.pkl    : (min, max) of each feature in the training
#                           data, used to detect out-of-range inputs
#   reference_stats.pkl   : what a healthy vehicle looks like (means,
#                           spreads, percentiles, demo-vehicle values)
# st.cache_resource loads them once instead of on every page update.
@st.cache_resource
def load_assets():
    return (
        joblib.load("models/gradient_boosting.pkl"),
        joblib.load("models/scaler.pkl"),
        joblib.load("models/feature_columns.pkl"),
        joblib.load("models/feature_ranges.pkl"),
        joblib.load("models/reference_stats.pkl"),
    )


model, scaler, feature_columns, feature_ranges, ref = load_assets()

# The wear index needs the reference saved by the latest train_model.py
if "wear_reference" not in ref:
    st.error("models/reference_stats.pkl is out of date. Run train_model.py again, "
             "then reload this page.")
    st.stop()

# ---------------------------------------------------------
# Input field definitions
# ---------------------------------------------------------
# One entry per model feature:
#   (column name in the dataset, label shown to the user,
#    min, max, default value, step)
# The column name must match the dataset header EXACTLY (including
# capitalisation) because it is used as the DataFrame column.
# Min/max are generous physical limits for the input boxes, wider than
# the range of the training data on purpose: values outside the trained
# range are still accepted, but trigger a warning (see below). Defaults
# are typical (median) values, so the initial state is a normal vehicle.
INPUT_FIELDS = [
    ("Engine RPM",           "Engine RPM",                 0,    8000,   2000,   100),
    ("Vehicle Speed",        "Vehicle Speed (km/h)",       0.0,  200.0,  56.0,   1.0),
    ("Engine Load",          "Engine Load (%)",            0.0,  100.0,  41.0,   1.0),
    ("Throttle Position",    "Throttle Position (%)",      0.0,  100.0,  24.0,   1.0),
    ("Coolant Temp",         "Coolant Temp (°C)",          0.0,  150.0,  100.0,  0.5),
    ("Oil Temp",             "Oil Temp (°C)",              0.0,  150.0,  94.0,   0.5),
    ("Oil Pressure",         "Oil Pressure (bar)",         0.0,  10.0,   1.8,    0.1),
    ("Fuel Pressure",        "Fuel Pressure (bar)",        0.0,  10.0,   3.4,    0.1),
    ("Manifold Pressure",    "Manifold Pressure (kPa)",    0.0,  150.0,  51.0,   1.0),
    ("Short Term Fuel Trim", "Short Term Fuel Trim (%)",   -25.0, 25.0,  1.0,    0.1),
    ("Battery Voltage",      "Battery Voltage (V)",        0.0,  20.0,   14.1,   0.1),
    ("Mileage",              "Mileage (km)",               0,    400000, 65000,  1000),
    ("KM Since Service",     "KM Since Last Service",      0,    60000,  5800,   100),
    ("Fuel Consumption",     "Fuel Consumption (L/100km)", 0.0,  30.0,   9.1,    0.1),
]

FIELD = {col: (label, lo, hi, default, step)
         for col, label, lo, hi, default, step in INPUT_FIELDS}
DEFAULTS = {col: default for col, _, _, _, default, _ in INPUT_FIELDS}

# Which input tab each field is shown on
INPUT_GROUPS = {
    "Engine":            ["Engine RPM", "Vehicle Speed", "Engine Load", "Throttle Position"],
    "Thermal & Fluids":  ["Coolant Temp", "Oil Temp", "Oil Pressure", "Fuel Pressure", "Manifold Pressure"],
    "Fuel & Power":      ["Short Term Fuel Trim", "Fuel Consumption", "Battery Voltage"],
    "Usage":             ["Mileage", "KM Since Service"],
}

# Vehicle systems shown as status rows: (name, icon, features that describe it)
COMPONENTS = [
    ("Cooling system",  "🌡️", ["Coolant Temp"]),
    ("Lubrication",     "🛢️", ["Oil Temp", "Oil Pressure"]),
    ("Electrical",      "🔋", ["Battery Voltage"]),
    ("Fuel system",     "⛽", ["Fuel Pressure", "Short Term Fuel Trim", "Fuel Consumption"]),
    ("Service history", "🔧", ["Mileage", "KM Since Service"]),
]

# The four readings drawn as gauges: (column, number of decimals)
GAUGES = [("Coolant Temp", 1), ("Oil Temp", 1), ("Oil Pressure", 2), ("Battery Voltage", 2)]

# A reading is "Watch" when it is at least 1 standard deviation worse than
# the healthy-vehicle average, and "Attention" at 2 or more.
WATCH_AT, ATTENTION_AT = 1.0, 2.0


# ---------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------
def short_name(column):
    """'Oil Pressure (bar)' -> 'Oil Pressure'"""
    return re.sub(r"\s*\(.*\)", "", FIELD[column][0])


def unit_of(column):
    """'Oil Pressure (bar)' -> 'bar'. Two fields have no unit in the label."""
    if column in ("KM Since Service",):
        return "km"
    match = re.search(r"\(([^)]*)\)", FIELD[column][0])
    return match.group(1) if match else ""


def fmt(value):
    """Number with thousands separators and no trailing zeros."""
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def with_unit(column, value):
    """'1.6%' for percentages, '102.5 °C' for everything else."""
    unit = unit_of(column)
    return f"{fmt(value)}{unit}" if unit == "%" else f"{fmt(value)} {unit}".strip()


def fit_to_widget(column, value):
    """Round a value to the widget's step and keep it inside its limits."""
    _, lo, hi, _, step = FIELD[column]
    value = min(max(value, lo), hi)
    if isinstance(step, int):
        return int(round(value / step) * step)
    return round(round(value / step) * step, 2)


def apply_values(values):
    """Button callback: write a set of readings into the input boxes."""
    for column, value in values.items():
        st.session_state[f"inp_{column}"] = fit_to_widget(column, value)


def severity_level(score):
    """score = standard deviations worse than a healthy vehicle.
    Rounded to 1 decimal first so the level always agrees with the number
    shown on screen (e.g. 1.96 is displayed as +2.0, so it counts as 2.0)."""
    score = round(score, 1)
    if score >= ATTENTION_AT:
        return "attention"
    return "watch" if score >= WATCH_AT else "normal"


def severity_colour(score):
    return {"attention": RED, "watch": AMBER, "normal": GREEN}[severity_level(score)]


def show_chart(fig, key):
    """Display a Plotly chart (works across Streamlit versions)."""
    config = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=config, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=config, key=key)


def health_gauge(column, decimals, value):
    """Gauge for one reading, with bands taken from healthy vehicles:
    green = within the normal range of healthy vehicles (up to their 90th
    percentile), amber = unusual (90th-99th percentile), red = more extreme
    than 99% of healthy vehicles. For features where LOWER is worse (oil
    pressure, battery voltage) the bands are mirrored."""
    q = ref["normal_q"]
    # Axis: the range healthy vehicles cover, plus a margin, but never
    # wider than the training data. Showing the full extreme range would
    # squash the useful part of the dial into a small corner.
    span = q[0.99][column] - q[0.01][column]
    lo = max(feature_ranges[column][0], q[0.01][column] - 0.5 * span)
    hi = min(feature_ranges[column][1], q[0.99][column] + 0.5 * span)
    clamp = lambda x: min(max(x, lo), hi)
    if ref["direction"][column] == 1:
        edges = [(lo, clamp(q[0.90][column]), GREEN),
                 (clamp(q[0.90][column]), clamp(q[0.99][column]), AMBER),
                 (clamp(q[0.99][column]), hi, RED)]
    else:
        edges = [(lo, clamp(q[0.01][column]), RED),
                 (clamp(q[0.01][column]), clamp(q[0.10][column]), AMBER),
                 (clamp(q[0.10][column]), hi, GREEN)]
    steps = [{"range": [a, b], "color": colour_alpha(c)} for a, b, c in edges]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": f" {unit_of(column)}", "valueformat": f".{decimals}f",
                "font": {"size": 19, "family": FONT, "color": INK}},
        domain={"x": [0, 1], "y": [0.06, 0.82]},
        title={"text": short_name(column), "font": {"size": 14, "color": MUTED}},
        gauge={
            "axis": {"range": [lo, hi], "nticks": 5,
                     "tickfont": {"size": 10, "color": MUTED}, "tickcolor": MUTED},
            "bar": {"color": CYAN, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0, "steps": steps,
        },
    ))
    fig.update_layout(height=185, margin=dict(l=22, r=22, t=26, b=4),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": INK})
    return fig


def colour_alpha(hex_colour, alpha=0.5):
    """'#22C55E' -> 'rgba(34,197,94,0.5)' (Plotly needs rgba for transparency)."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown("""
<div class="app-header">
    <div>
        <div class="app-title">VEHICLE HEALTH MONITOR</div>
        <div class="app-sub">Machine-learning predictive maintenance for passenger vehicles</div>
    </div>
    <div class="pill"><span class="dot"></span>Gradient Boosting model &middot; live</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Input boxes: the first time the page loads, set every box to its default.
# Afterwards Streamlit keeps each value in st.session_state under the
# key "inp_<column name>", which is also how the demo buttons change them.
# ---------------------------------------------------------
for column, default in DEFAULTS.items():
    st.session_state.setdefault(f"inp_{column}", default)

left, right = st.columns([4, 8], gap="large")

# ---------------------------------------------------------
# LEFT: demo vehicles and input boxes
# ---------------------------------------------------------
with left:
    with st.container(key="card_demo"):
        st.markdown('<div class="card-title">Demo vehicles</div>', unsafe_allow_html=True)
        # The demo vehicles use the MEDIAN reading of each condition class
        # (Normal / Warning / Critical) in the training data.
        presets = ref["preset_values"]
        b1, b2 = st.columns(2)
        b1.button("✅ Healthy", on_click=apply_values, args=(presets["Normal"],))
        b2.button("🟠 Worn", on_click=apply_values, args=(presets["Warning"],))
        b3, b4 = st.columns(2)
        b3.button("🔴 Critical", on_click=apply_values, args=(presets["Critical"],))
        b4.button("↺ Reset", on_click=apply_values, args=(DEFAULTS,))

    with st.container(key="card_inputs"):
        st.markdown('<div class="card-title">Vehicle readings</div>', unsafe_allow_html=True)
        tabs = st.tabs(list(INPUT_GROUPS))
        for tab, columns in zip(tabs, INPUT_GROUPS.values()):
            with tab:
                grid = st.columns(2)
                for i, column in enumerate(columns):
                    label, lo, hi, _, step = FIELD[column]
                    with grid[i % 2]:
                        # Only show as many decimals as the step needs
                        if isinstance(step, int):
                            box_format = None
                        elif step >= 1:
                            box_format = "%.0f"
                        elif step >= 0.5:
                            box_format = "%.1f"
                        else:
                            box_format = "%.2f"
                        st.number_input(label, min_value=lo, max_value=hi,
                                        step=step, key=f"inp_{column}",
                                        format=box_format)

    with st.container(key="card_help"):
        st.markdown("""
        <div class="card-title">How to read this page</div>
        <div class="help-text">
            <b>1.</b> Pick a demo vehicle or type your own readings.<br>
            <b>2.</b> The <b>Assessment</b> is the model's verdict; the ring shows how
            likely it is that the vehicle needs maintenance.<br>
            <b>3.</b> The gauges and bar chart show <i>why</i>: readings that are
            unusual for a healthy vehicle push the verdict towards maintenance.
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Predict (runs on every change, so the page is always up to date)
# ---------------------------------------------------------
input_dict = {column: st.session_state[f"inp_{column}"] for column in DEFAULTS}

# CRITICAL: reordering columns to match feature_columns is required.
# scikit-learn models do not check column names - they only look at
# column POSITION. Without this reindexing step, predictions would be
# silently wrong if the input order ever differed from training.
input_data = pd.DataFrame([input_dict])[feature_columns]

# Scale the input using the SAME scaler fitted during training - never
# create a new scaler here, or the input won't be on the same numeric
# scale the model was trained on.
input_scaled = scaler.transform(input_data)

prediction = int(model.predict(input_scaled)[0])        # 1 = maintenance
probability = model.predict_proba(input_scaled)[0]      # [P(normal), P(maintenance)]
risk = float(probability[1])
confidence = float(max(probability))

# Wear index (0-100): how much use the vehicle has seen, from Mileage and
# KM Since Service ranked against the training vehicles (see wear_index.py).
# It is descriptive only and is not passed to the model.
wear_reference = ref["wear_reference"]
wear_value = float(wear_index(input_dict, wear_reference))
wear_label = wear_band(wear_value)
mileage_pct = float(percentile_rank(input_dict["Mileage"], wear_reference["Mileage"]))
service_pct = float(percentile_rank(input_dict["KM Since Service"],
                                    wear_reference["KM Since Service"]))

# Inputs outside the range seen during training: the model has never seen
# values like these, so its prediction is an extrapolation.
out_of_range = [
    (column, input_dict[column], lo, hi)
    for column, (lo, hi) in feature_ranges.items()
    if not (lo <= input_dict[column] <= hi)
]

# How much WORSE than a typical healthy vehicle is each health indicator?
# Measured in standard deviations; positive = in the unhealthy direction
# (e.g. hotter than healthy, or lower oil pressure than healthy).
indicators = ref["indicator_features"]
worse_by = {
    column: ref["direction"][column]
            * (input_dict[column] - ref["normal_mean"][column])
            / ref["normal_std"][column]
    for column in indicators
}

# Which assessment to show. If any reading is outside the trained range the
# model's answer cannot be trusted, so the page says so instead of showing
# a confident verdict.
out_of_range_columns = {column for column, _, _, _ in out_of_range}
if out_of_range:
    verdict_state = "unsure"
else:
    verdict_state = "bad" if prediction == 1 else "ok"

VERDICT_TEXT = {
    "ok":     ("✅", "Vehicle Normal",
               "These readings resemble healthy vehicles. No maintenance action is needed right now."),
    "bad":    ("⚠️", "Maintenance Recommended",
               "These readings resemble vehicles that were flagged for maintenance. An inspection is advised."),
    "unsure": ("❔", "Result Unreliable",
               "Some readings are outside the range the model was trained on, so its answer "
               "cannot be trusted. See the warning below."),
}

# ---------------------------------------------------------
# RIGHT: verdict, gauges, explanation
# ---------------------------------------------------------
with right:
    # ---- Verdict + maintenance-risk ring ----
    with st.container(key="card_verdict"):
        verdict_col, ring_col = st.columns([3, 2])
        with verdict_col:
            st.markdown('<div class="card-title">Assessment</div>', unsafe_allow_html=True)
            icon, label, sub = VERDICT_TEXT[verdict_state]
            if verdict_state == "unsure":
                raw = "Maintenance Recommended" if prediction == 1 else "Vehicle Normal"
                meta = (f"Raw model output (not reliable): <b>{raw}</b>, "
                        f"confidence {confidence * 100:.1f}%")
            else:
                meta = f"Model confidence: <b>{confidence * 100:.1f}%</b>"
            st.markdown(f"""
            <div class="verdict verdict-{verdict_state}">
                <div class="verdict-icon">{icon}</div>
                <div>
                    <div class="verdict-label">{label}</div>
                    <div class="verdict-sub">{sub}</div>
                </div>
            </div>
            <div class="verdict-meta">{meta}</div>
            """, unsafe_allow_html=True)
        with ring_col:
            ring_colour = {"ok": GREEN, "bad": RED, "unsure": MUTED}[verdict_state]
            ring = go.Figure(go.Pie(
                values=[risk, 1 - risk], hole=0.78, sort=False, direction="clockwise",
                marker={"colors": [ring_colour, TRACK], "line": {"width": 0}},
                textinfo="none", hoverinfo="skip",
            ))
            ring.add_annotation(text=f"<b>{risk * 100:.0f}%</b>", x=0.5, y=0.55,
                                showarrow=False,
                                font={"size": 32, "family": FONT, "color": INK})
            ring.add_annotation(
                text="RAW MODEL RISK" if verdict_state == "unsure" else "MAINTENANCE RISK",
                x=0.5, y=0.36, showarrow=False, font={"size": 10, "color": MUTED})
            ring.update_layout(height=190, margin=dict(l=0, r=0, t=0, b=0),
                               showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
            show_chart(ring, "ring")

    # ---- Warning when any reading is outside the trained range ----
    if out_of_range:
        lines = "\n".join(
            f"- **{short_name(column)}**: entered {fmt(value)}, "
            f"training data covers {fmt(lo)} to {fmt(hi)}"
            for column, value, lo, hi in out_of_range
        )
        st.warning(
            "**Input outside the trained range.** The model was not trained "
            "on values like these, so this prediction is an extrapolation "
            "and may be unreliable, even if the confidence looks high.\n\n"
            + lines
        )

    # ---- Four health gauges ----
    with st.container(key="card_gauges"):
        st.markdown('<div class="card-title">Key health indicators</div>', unsafe_allow_html=True)
        gauge_cols = st.columns(len(GAUGES))
        for gauge_col, (column, decimals) in zip(gauge_cols, GAUGES):
            with gauge_col:
                show_chart(health_gauge(column, decimals, input_dict[column]), f"gauge_{column}")
        st.markdown(f"""
        <div class="legend">Colour bands show how common a reading is among healthy vehicles:
            <span class="swatch" style="background:{GREEN}"></span>normal range
            <span class="swatch" style="background:{AMBER}"></span>unusual
            <span class="swatch" style="background:{RED}"></span>extreme</div>
        """, unsafe_allow_html=True)

    # ---- Wear index: how much use the vehicle has seen ----
    # Descriptive only (not a model input). Mileage and KM Since Service are
    # ranked against the training vehicles and averaged into one 0-100 number.
    with st.container(key="card_wear"):
        st.markdown('<div class="card-title">Wear index</div>', unsafe_allow_html=True)
        wear_text_col, wear_bar_col = st.columns([4, 7])
        wear_colour = WEAR_COLOURS[wear_label]
        with wear_text_col:
            st.markdown(f"""
            <div class="verdict-label" style="color:{wear_colour};">{wear_value:.0f} / 100</div>
            <div class="verdict-sub"><b style="color:{wear_colour};">{wear_label}</b> wear.
            Mileage is higher than {mileage_pct:.0f}% of the training vehicles, and the
            distance since the last service is higher than {service_pct:.0f}%.</div>
            """, unsafe_allow_html=True)
        with wear_bar_col:
            wear_edges = [0.0] + list(BAND_EDGES) + [100.0]
            wear_steps = [{"range": [a, b], "color": colour_alpha(WEAR_COLOURS[name])}
                          for a, b, name in zip(wear_edges[:-1], wear_edges[1:], BAND_NAMES)]
            wear_fig = go.Figure(go.Indicator(
                mode="gauge", value=wear_value,
                gauge={"shape": "bullet",
                       "axis": {"range": [0, 100], "tickvals": wear_edges,
                                "tickfont": {"size": 10, "color": MUTED}, "tickcolor": MUTED},
                       "bar": {"color": CYAN, "thickness": 0.35},
                       "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0, "steps": wear_steps},
            ))
            wear_fig.update_layout(height=100, margin=dict(l=10, r=10, t=10, b=30),
                                   paper_bgcolor="rgba(0,0,0,0)", font={"color": INK})
            show_chart(wear_fig, "wear")
            swatches = " ".join(
                f'<span class="swatch" style="background:{WEAR_COLOURS[name]}"></span>{name}'
                for name in BAND_NAMES)
            st.markdown(f'<div class="legend">{swatches}</div>', unsafe_allow_html=True)

    # ---- Why chart + system status rows ----
    why_col, systems_col = st.columns([7, 5])

    with why_col:
        with st.container(key="card_why"):
            st.markdown('<div class="card-title">How unusual is each reading?</div>',
                        unsafe_allow_html=True)
            ordered = sorted(indicators, key=lambda c: worse_by[c])   # worst ends up on top
            scores = [worse_by[c] for c in ordered]
            names = [short_name(c) for c in ordered]
            shown = [min(max(s, -2), 4) for s in scores]            # keep bars on the axis
            why = go.Figure(go.Bar(
                x=shown, y=names, orientation="h",
                # grey bar = reading is outside the trained range
                marker={"color": [MUTED if c in out_of_range_columns else severity_colour(s)
                                  for c, s in zip(ordered, scores)]},
                text=[f"{s:+.1f}" for s in scores], textposition="outside",
                textfont={"color": INK, "size": 11}, cliponaxis=False,
                customdata=[with_unit(c, input_dict[c]) for c in ordered],
                hovertemplate="%{y}: %{customdata}<br>%{x:+.1f} SD from healthy average<extra></extra>",
            ))
            # Dotted lines mark where a reading becomes "Watch" and "Attention"
            # (labels sit on opposite sides of their lines so they never overlap)
            for line_at, tag, anchor in ((WATCH_AT, "watch", "right"),
                                         (ATTENTION_AT, "attention", "left")):
                why.add_vline(x=line_at, line={"color": MUTED, "width": 1, "dash": "dot"})
                why.add_annotation(x=line_at, y=1.0, yref="paper", yanchor="bottom",
                                   xanchor=anchor, text=tag, showarrow=False,
                                   font={"size": 10, "color": MUTED})
            why.add_vline(x=0, line={"color": MUTED, "width": 1})
            why.update_layout(
                height=330, margin=dict(l=0, r=30, t=26, b=40),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis={"range": [-3.2, 4.8], "zeroline": False, "showgrid": False,
                       "tickfont": {"color": MUTED, "size": 10},
                       "title": {"text": "Standard deviations worse than a healthy vehicle →",
                                 "font": {"size": 11, "color": MUTED}}},
                yaxis={"tickfont": {"color": INK, "size": 12}},
                bargap=0.35, font={"color": INK},
            )
            show_chart(why, "why")

    with systems_col:
        with st.container(key="card_systems"):
            st.markdown('<div class="card-title">Vehicle systems</div>', unsafe_allow_html=True)
            rows = ""
            for name, icon, columns in COMPONENTS:
                worst = max(columns, key=lambda c: worse_by[c])
                if out_of_range_columns & set(columns):
                    # A reading outside the trained range cannot be judged
                    worst = next(c for c in columns if c in out_of_range_columns)
                    chip_class, chip_text = "chip-na", "Out of range"
                else:
                    level = severity_level(worse_by[worst])
                    chip_class = {"attention": "chip-bad", "watch": "chip-warn", "normal": "chip-ok"}[level]
                    chip_text = level.capitalize()
                detail = f"{short_name(worst)}: {with_unit(worst, input_dict[worst])}"
                rows += (f'<div class="comp"><div class="comp-icon">{icon}</div>'
                         f'<div class="comp-main"><div class="comp-name">{name}</div>'
                         f'<div class="comp-detail">{detail}</div></div>'
                         f'<div class="chip {chip_class}">{chip_text}</div></div>')
            st.markdown(rows, unsafe_allow_html=True)

    # ---- Raw probabilities and notes ----
    with st.expander("Model details and raw probabilities"):
        st.write(f"Probability - Normal (0): {probability[0] * 100:.1f}%")
        st.write(f"Probability - Needs Maintenance (1): {probability[1] * 100:.1f}%")
        st.caption(
            "The verdict and risk come from the Gradient Boosting model. The gauge "
            "bands, the 'how unusual' chart and the system status rows are descriptive "
            "statistics of healthy vehicles in the training data (Watch = 1 standard "
            "deviation worse than the healthy average, Attention = 2 or more). "
            "They help explain the readings but are not model outputs. The wear index "
            "combines Mileage and KM Since Service (each ranked against the training "
            "vehicles, equal weights); it is a descriptive summary and is not passed "
            "to the model."
        )

st.markdown(
    '<div class="footer-caption">Prototype for academic demonstration - '
    'Predictive Maintenance System for Passenger Vehicles</div>',
    unsafe_allow_html=True
)
