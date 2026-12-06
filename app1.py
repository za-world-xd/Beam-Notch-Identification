"""
Physics-Informed Beam Damage Identification Platform
=====================================================
A clean, modular, and responsive Streamlit interface designed for vibration-based
structural health monitoring (SHM) using Physics-Informed Neural Networks (PINN).

Dependencies:
    pip install streamlit plotly pandas numpy
"""

from dataclasses import dataclass
from datetime import datetime
import io
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. DESIGN SYSTEM & REFINED INTERACTIVE CSS
# ==============================================================================

st.set_page_config(
    page_title="PINN Beam Damage Detection Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-primary: #090d16;
        --bg-surface: rgba(17, 24, 39, 0.7);
        --bg-surface-hover: rgba(30, 41, 59, 0.8);
        --border-subtle: rgba(255, 255, 255, 0.08);
        --border-focus: rgba(99, 102, 241, 0.5);
        --accent-primary: #6366f1;
        --accent-hover: #4f46e5;
        --accent-press: #3730a3;
        --accent-glow: rgba(99, 102, 241, 0.25);
        --text-headline: #f8fafc;
        --text-body: #94a3b8;
        --text-muted: #64748b;
        --spring-transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-headline);
        background-color: var(--bg-primary);
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Ambient Background Glow */
    .stApp {
        background: radial-gradient(circle at 10% 10%, rgba(99, 102, 241, 0.05) 0%, transparent 40%),
                    radial-gradient(circle at 90% 90%, rgba(14, 165, 233, 0.04) 0%, transparent 40%),
                    var(--bg-primary);
    }

    /* Modern Glassmorphic Metric Cards */
    .metric-card {
        background: var(--bg-surface);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 20px 22px;
        position: relative;
        overflow: hidden;
        transition: var(--spring-transition);
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.4);
    }
    .metric-card:hover {
        transform: translateY(-2px);
        background: var(--bg-surface-hover);
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 12px 28px -4px rgba(0, 0, 0, 0.5), 0 0 15px var(--accent-glow);
    }
    .metric-card:active {
        transform: translateY(0px) scale(0.99);
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #ffffff;
        margin: 6px 0;
    }
    .metric-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
    }
    .metric-delta {
        font-size: 0.80rem;
        font-weight: 500;
    }

    /* =========================================================================
       SIDEBAR RECTANGULAR BUTTONS WITH MODERN MICRO-INTERACTIONS
       ========================================================================= */
    [data-testid="stSidebar"] {
        background-color: rgba(10, 14, 23, 0.95);
        border-right: 1px solid var(--border-subtle);
    }

    [data-testid="stSidebar"] div[role="radiogroup"] {
        display: flex;
        flex-direction: column;
        gap: 6px;
    }

    /* Hide native radio button indicators */
    [data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"],
    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    /* Button Surface styling */
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        background: transparent;
        border: 1px solid transparent;
        border-radius: 9px !important;
        padding: 10px 14px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: var(--spring-transition) !important;
        user-select: none;
    }

    /* Button Typography */
    [data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        color: var(--text-body) !important;
        margin: 0 !important;
        letter-spacing: -0.01em;
        transition: color 0.15s ease;
    }

    /* Hover State */
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.04) !important;
        border-color: rgba(255, 255, 255, 0.06) !important;
        transform: translateX(4px);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover p {
        color: #ffffff !important;
    }

    /* Press / Active Click State */
    [data-testid="stSidebar"] div[role="radiogroup"] label:active {
        transform: scale(0.97) translateX(2px) !important;
        background: rgba(255, 255, 255, 0.08) !important;
    }

    /* Selected State (Linear Gradient + Glow) */
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(99, 102, 241, 0.05) 100%) !important;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 4px 16px -2px rgba(99, 102, 241, 0.25) !important;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #818cf8 !important;
        font-weight: 600 !important;
    }

    /* =========================================================================
       GLOBAL BUTTON & INPUT ELEVATION
       ========================================================================= */
    /* Primary buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        border: 1px solid #818cf8 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 10px rgba(99, 102, 241, 0.3) !important;
        transition: var(--spring-transition) !important;
    }
    button[kind="primary"]:hover {
        background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.45) !important;
        transform: translateY(-1px);
    }
    button[kind="primary"]:active {
        transform: translateY(1px) scale(0.98) !important;
        box-shadow: 0 1px 4px rgba(99, 102, 241, 0.2) !important;
    }

    /* Secondary buttons */
    button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 8px !important;
        transition: var(--spring-transition) !important;
    }
    button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.06) !important;
        border-color: rgba(255, 255, 255, 0.2) !important;
        transform: translateY(-1px);
    }
    button[kind="secondary"]:active {
        transform: translateY(1px) scale(0.98) !important;
    }

    /* Scrollable Container Border Enhancement */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(13, 17, 28, 0.6);
        backdrop-filter: blur(8px);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 8px;
    }

    /* Custom Slim Scrollbars */
    ::-webkit-scrollbar {
        width: 5px;
        height: 5px;
    }
    ::-webkit-scrollbar-track {
        background: transparent;
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.12);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.24);
    }

    .block-container {
        max-width: 1480px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    .page-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(129, 140, 248, 0.22);
        border-radius: 18px;
        background:
            radial-gradient(ellipse at 85% 0%, rgba(99, 102, 241, 0.2), transparent 48%),
            linear-gradient(120deg, rgba(17, 24, 39, 0.96), rgba(15, 23, 42, 0.76));
        box-shadow: 0 16px 42px rgba(0, 0, 0, 0.2);
    }
    .page-hero h1 {
        margin: 0.25rem 0 0.35rem;
        color: #f8fafc;
        font-size: clamp(1.45rem, 3vw, 2rem);
        font-weight: 700;
        letter-spacing: -0.045em;
    }
    .page-hero p {
        margin: 0;
        color: #94a3b8;
        font-size: 0.9rem;
    }
    .hero-eyebrow {
        color: #a5b4fc;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }
    .hero-status {
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        flex: 0 0 auto;
        padding: 0.55rem 0.8rem;
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.08);
        color: #a7f3d0;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .hero-status span {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 12px rgba(52, 211, 153, 0.8);
    }
    .metric-card {
        min-height: 132px;
        padding: 18px;
        border-radius: 15px;
        background: linear-gradient(145deg, rgba(20, 28, 45, 0.92), rgba(13, 18, 30, 0.86));
    }
    .metric-label {
        font-size: 0.68rem;
        letter-spacing: 0.055em;
    }
    .metric-value {
        font-size: clamp(1.2rem, 2.1vw, 1.55rem);
        overflow-wrap: normal;
    }
    .metric-delta {
        font-size: 0.72rem;
        line-height: 1.45;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px 9px 0 0;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        overflow: hidden;
    }
    div[data-testid="stPlotlyChart"] {
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.28);
        padding: 0.35rem;
    }

    @media (max-width: 760px) {
        .block-container {
            padding: 1rem 1rem 2rem;
        }
        .page-hero {
            align-items: flex-start;
            flex-direction: column;
            padding: 1.25rem;
        }
        .metric-card {
            min-height: 118px;
        }
    }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

CANTILEVER_EIGEN_ROOTS = [1.875104, 4.694091, 7.854757, 10.995541, 14.137168]


@dataclass
class BeamParameters:
    length: float = 0.800  # meters
    width: float = 0.025  # meters
    height: float = 0.005  # meters (thickness)
    youngs_modulus: float = 205e9  # Pascals (205 GPa)
    density: float = 7850.0  # kg/m^3
    damping_ratio: float = 0.012  # Modal damping ratio

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def moment_of_inertia(self) -> float:
        return (self.width * (self.height**3)) / 12.0

    @property
    def mass_per_unit_length(self) -> float:
        return self.density * self.area

    def compute_natural_frequencies(self, num_modes: int = 5) -> list[float]:
        freqs = []
        c = np.sqrt(
            (self.youngs_modulus * self.moment_of_inertia)
            / self.mass_per_unit_length
        )
        for i in range(min(num_modes, len(CANTILEVER_EIGEN_ROOTS))):
            beta_n = CANTILEVER_EIGEN_ROOTS[i]
            fn = ((beta_n**2) / (2.0 * np.pi * (self.length**2))) * c
            freqs.append(round(fn, 3))
        return freqs


# ==============================================================================
# 2. STATE INITIALIZATION
# ==============================================================================


def initialize_session_state() -> None:
    if "beam_params" not in st.session_state:
        st.session_state.beam_params = BeamParameters()

    if "sensor_locations" not in st.session_state:
        st.session_state.sensor_locations = [0.10, 0.50, 0.85]

    if "database_records" not in st.session_state:
        st.session_state.database_records = [
            {
                "case_id": "SYN-BM-001",
                "specimen": "Cantilever Mild Steel",
                "state": "Healthy",
                "notch_depth_mm": 0.0,
                "notch_loc_ratio": 0.0,
                "fn_mode1_hz": 6.449,
                "fn_mode2_hz": 40.417,
                "pinn_predicted_xi": None,
                "pinn_predicted_d": 0.00,
                "loc_error_pct": 0.0,
                "status": "Verified",
            },
            {
                "case_id": "SYN-BM-002",
                "specimen": "Cantilever Mild Steel",
                "state": "Damaged",
                "notch_depth_mm": 0.5,
                "notch_loc_ratio": 0.25,
                "fn_mode1_hz": 6.381,
                "fn_mode2_hz": 40.354,
                "pinn_predicted_xi": 0.254,
                "pinn_predicted_d": 0.098,
                "loc_error_pct": 1.6,
                "status": "Processed",
            },
            {
                "case_id": "SYN-BM-003",
                "specimen": "Cantilever Mild Steel",
                "state": "Damaged",
                "notch_depth_mm": 1.5,
                "notch_loc_ratio": 0.50,
                "fn_mode1_hz": 6.221,
                "fn_mode2_hz": 39.812,
                "pinn_predicted_xi": 0.496,
                "pinn_predicted_d": 0.292,
                "loc_error_pct": 0.8,
                "status": "Processed",
            },
        ]

    if "ansys_table" not in st.session_state:
        st.session_state.ansys_table = pd.DataFrame(
            {
                "Mode": [1, 2, 3, 4, 5],
                "Theory (Hz)": [6.449, 40.417, 113.169, 221.766, 366.595],
                "ANSYS Line FE (Hz)": [
                    6.449,
                    40.408,
                    113.111,
                    221.556,
                    366.040,
                ],
                "ANSYS Solid FE (Hz)": [
                    6.461,
                    40.481,
                    113.322,
                    222.001,
                    366.856,
                ],
                "Discrepancy vs Theory (%)": [
                    0.177,
                    0.158,
                    0.135,
                    0.106,
                    0.071,
                ],
            }
        )

    if "pinn_runs" not in st.session_state:
        st.session_state.pinn_runs = []

    if "last_pinn_result" not in st.session_state:
        st.session_state.last_pinn_result = None


initialize_session_state()

# ==============================================================================
# 3. HIGH-PERFORMANCE PLOTTING ENGINE (PLOTLY)
# ==============================================================================


def clean_plot_layout(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=15, r=15, t=35, b=15),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,17,23,0.3)",
        font=dict(family="Plus Jakarta Sans", size=11, color="#94a3b8"),
        title_font=dict(
            family="Plus Jakarta Sans", size=13, color="#f8fafc"
        ),
        hoverlabel=dict(
            bgcolor="#1e293b",
            font_size=12,
            font_family="JetBrains Mono",
            bordercolor="rgba(255,255,255,0.1)",
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.05)",
        zerolinecolor="rgba(255,255,255,0.1)",
        showline=False,
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.05)",
        zerolinecolor="rgba(255,255,255,0.1)",
        showline=False,
    )
    return fig


def plot_beam_schematic(
    length: float,
    sensors: list[float],
    damage_loc: float | None = None,
    damage_sev: float = 0.0,
) -> go.Figure:
    fig = go.Figure()

    fig.add_shape(
        type="rect",
        x0=0,
        y0=-0.04,
        x1=length,
        y1=0.04,
        line=dict(color="#6366f1", width=2),
        fillcolor="rgba(99, 102, 241, 0.12)",
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=-0.12,
        x1=0,
        y1=0.12,
        line=dict(color="#f43f5e", width=5),
    )

    for idx, s in enumerate(sensors):
        x_coord = s * length
        fig.add_trace(
            go.Scatter(
                x=[x_coord],
                y=[0.04],
                mode="markers+text",
                name=f"Sensor S{idx+1}",
                marker=dict(symbol="triangle-down", size=13, color="#10b981"),
                text=[f"S{idx+1} ({x_coord:.2f}m)"],
                textposition="top center",
                showlegend=False,
            )
        )

    if damage_loc is not None and damage_sev > 0:
        d_x = damage_loc * length
        fig.add_trace(
            go.Scatter(
                x=[d_x],
                y=[0.0],
                mode="markers+text",
                name="Loss Notch",
                marker=dict(
                    symbol="x-thin",
                    size=16,
                    color="#f59e0b",
                    line=dict(width=3, color="#f59e0b"),
                ),
                text=[f"Notch: d={damage_sev:.1%}"],
                textposition="bottom center",
                showlegend=False,
            )
        )

    fig.update_xaxes(
        title_text="Beam Longitudinal Coordinate x (m)",
        range=[-0.05 * length, 1.05 * length],
    )
    fig.update_yaxes(visible=False, range=[-0.25, 0.25])
    return clean_plot_layout(fig, height=220)


def render_metric_card(label: str, value: str, note: str, color: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-delta" style="color: {color};">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(screen_name: str) -> None:
    st.markdown(
        f"""
        <div class="page-hero">
            <div>
                <div class="hero-eyebrow">PINN · Structural Health Monitoring</div>
                <h1>{screen_name}</h1>
                <p>Beam diagnostics, modal validation, and damage localization in one workspace.</p>
            </div>
            <div class="hero-status"><span></span>Interactive demo</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def parse_records_upload(uploaded_file) -> list[dict]:
    filename = uploaded_file.name.lower()
    content = uploaded_file.getvalue()

    if filename.endswith(".json"):
        rows = json.loads(content.decode("utf-8-sig"))
    elif filename.endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(content))
        rows = frame.astype(object).where(pd.notna(frame), None).to_dict(
            orient="records"
        )
    else:
        raise ValueError("Choose a JSON or CSV file.")

    if not isinstance(rows, list) or not rows:
        raise ValueError("The file must contain a non-empty list of records.")

    required_fields = {"case_id", "specimen", "state", "status"}
    numeric_fields = {
        "notch_depth_mm",
        "notch_loc_ratio",
        "fn_mode1_hz",
        "fn_mode2_hz",
        "pinn_predicted_xi",
        "pinn_predicted_d",
        "loc_error_pct",
    }
    fields = (
        "case_id",
        "specimen",
        "state",
        "notch_depth_mm",
        "notch_loc_ratio",
        "fn_mode1_hz",
        "fn_mode2_hz",
        "pinn_predicted_xi",
        "pinn_predicted_d",
        "loc_error_pct",
        "status",
    )
    existing_ids = {
        str(record.get("case_id", "")).strip()
        for record in st.session_state.database_records
    }
    imported_ids = set()
    normalized_rows = []

    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Record {row_number} must be an object.")
        missing_fields = required_fields - row.keys()
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"Record {row_number} is missing: {missing}.")

        record = {field: row.get(field) for field in fields}
        for field in ("case_id", "specimen", "state", "status"):
            value = record[field]
            record[field] = (
                ""
                if value is None or pd.isna(value)
                else str(value).strip()
            )

        if not record["case_id"] or not record["specimen"]:
            raise ValueError(
                f"Record {row_number} needs a case ID and specimen name."
            )
        if record["state"] not in {"Healthy", "Damaged"}:
            raise ValueError(
                f"Record {row_number} has an unsupported health state."
            )
        if record["status"] not in {"Verified", "Processed"}:
            raise ValueError(
                f"Record {row_number} has an unsupported verification status."
            )
        if record["case_id"] in existing_ids or record["case_id"] in imported_ids:
            raise ValueError(f"Duplicate case ID: {record['case_id']}.")

        for field in numeric_fields:
            value = record[field]
            if value is not None and not pd.isna(value):
                try:
                    record[field] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Record {row_number} has a non-numeric {field} value."
                    ) from exc
            else:
                record[field] = None

        imported_ids.add(record["case_id"])
        normalized_rows.append(record)

    return normalized_rows


# ==============================================================================
# 4. VIEW CONTROLLERS (5 PRIMARY SCREENS)
# ==============================================================================


def screen_dashboard():
    with st.container():
        st.markdown("### Structural Health Monitoring — Executive KPI Dashboard")
        st.caption(
            "Live summary of the active beam, reference model, repository, and demonstration runs."
        )

        records = st.session_state.database_records
        run_count = len(st.session_state.pinn_runs)
        loc_errors = [
            float(record["loc_error_pct"])
            for record in records
            if record.get("loc_error_pct") is not None
            and float(record["loc_error_pct"]) > 0
        ]
        mean_error = float(np.mean(loc_errors)) if loc_errors else None
        latest_run = st.session_state.last_pinn_result
        sensor_summary = " · ".join(
            f"{location:.2f}L" for location in st.session_state.sensor_locations
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card(
                "Repository cases",
                str(len(records)),
                "Available vibration records",
                "#818cf8",
            )
        with c2:
            render_metric_card(
                "Sensor array",
                str(len(st.session_state.sensor_locations)),
                sensor_summary,
                "#34d399",
            )
        with c3:
            render_metric_card(
                "Mean localization error",
                f"{mean_error:.2f}%" if mean_error is not None else "—",
                "Across records with a known damage location",
                "#34d399",
            )
        with c4:
            render_metric_card(
                "PINN demo runs",
                str(run_count),
                (
                    f"Latest localization error: {latest_run['loc_error_pct']:.2f}%"
                    if latest_run
                    else "Run the estimator to see a result"
                ),
                "#fbbf24",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        col_l, col_r = st.columns([1.1, 0.9])

        with col_l:
            st.markdown(
                "**Beam Spatial Configuration & Instrumentation**"
            )
            p = st.session_state.beam_params
            fig_schematic = plot_beam_schematic(
                p.length, st.session_state.sensor_locations
            )
            st.plotly_chart(
                fig_schematic,
                width="stretch",
                config={"displayModeBar": False},
            )

        with col_r:
            st.markdown(
                "**Reference Modal Frequencies**"
            )
            modal_data = st.session_state.ansys_table
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(
                    x=modal_data["Mode"],
                    y=modal_data["Theory (Hz)"],
                    mode="lines+markers",
                    name="Euler–Bernoulli theory",
                    line=dict(color="#818cf8", width=2),
                    marker=dict(size=7),
                )
            )
            fig_loss.add_trace(
                go.Scatter(
                    x=modal_data["Mode"],
                    y=modal_data["ANSYS Solid FE (Hz)"],
                    mode="lines+markers",
                    name="ANSYS solid FE",
                    line=dict(color="#10b981", width=2),
                    marker=dict(size=7),
                )
            )
            fig_loss.update_yaxes(title_text="Natural frequency (Hz)")
            fig_loss.update_xaxes(title_text="Mode number", dtick=1)
            fig_loss = clean_plot_layout(fig_loss, height=250)
            st.plotly_chart(
                fig_loss,
                width="stretch",
                config={"displayModeBar": False},
            )

        st.markdown("**Repository activity**")
        df_display = pd.DataFrame(records)
        st.dataframe(df_display, width="stretch", hide_index=True)


def screen_beam_setup():
    with st.container():
        st.markdown("### Beam Geometry, Material & Sensor Array Configuration")
        st.caption(
            "Update geometry, material constants, and sensor positions; the spectrum refreshes from the applied configuration."
        )

        p = st.session_state.beam_params
        col1, col2 = st.columns([1, 1.3])

        with col1:
            st.markdown("##### 1. Structural Properties")
            length = st.number_input(
                "Free Span Length L (m)",
                min_value=0.1,
                max_value=3.0,
                value=float(p.length),
                step=0.05,
            )
            width = st.number_input(
                "Cross Section Width b (m)",
                min_value=0.005,
                max_value=0.2,
                value=float(p.width),
                step=0.005,
                format="%.4f",
            )
            height = st.number_input(
                "Bending Thickness h (m)",
                min_value=0.001,
                max_value=0.05,
                value=float(p.height),
                step=0.001,
                format="%.4f",
            )

            st.markdown("##### 2. Material Constants")
            c_mat1, c_mat2 = st.columns(2)
            e_gpa = c_mat1.number_input(
                "Young's Modulus E (GPa)",
                value=float(p.youngs_modulus / 1e9),
                step=1.0,
            )
            rho = c_mat2.number_input(
                "Density ρ (kg/m³)",
                value=float(p.density),
                step=50.0,
            )

            st.markdown("##### 3. Accelerometer Locations (x/L)")
            s1 = st.slider("Sensor 1 (Root Proximity)", 0.05, 0.35, 0.10, 0.01)
            s2 = st.slider("Sensor 2 (Mid-Span)", 0.40, 0.65, 0.50, 0.01)
            s3 = st.slider("Sensor 3 (Tip Proximity)", 0.70, 0.95, 0.85, 0.01)

            if st.button("Apply Parameters", type="primary"):
                st.session_state.beam_params = BeamParameters(
                    length=length,
                    width=width,
                    height=height,
                    youngs_modulus=e_gpa * 1e9,
                    density=rho,
                )
                st.session_state.sensor_locations = [s1, s2, s3]
                st.success("Beam configuration updated successfully.")
                p = st.session_state.beam_params

        with col2:
            st.markdown("##### Visual Layout & Theoretical Spectrum")
            fig = plot_beam_schematic(
                p.length, st.session_state.sensor_locations
            )
            st.plotly_chart(
                fig, width="stretch", config={"displayModeBar": False}
            )

            freqs = p.compute_natural_frequencies(5)
            metrics_df = pd.DataFrame(
                {
                    "Mode Number": [f"Mode {i+1}" for i in range(5)],
                    "Root (β_n)": CANTILEVER_EIGEN_ROOTS,
                    "Theoretical Natural Frequency (Hz)": freqs,
                    "Characteristic Form": [
                        "1st Bending",
                        "2nd Bending",
                        "3rd Bending",
                        "4th Bending",
                        "5th Bending",
                    ],
                }
            )
            st.dataframe(metrics_df, width="stretch", hide_index=True)

            st.info(
                f"**Cross Section Summary**: Area = {p.area:.3e} m² | Second Moment of Area I = {p.moment_of_inertia:.3e} m⁴ | Linear Mass μ = {p.mass_per_unit_length:.3f} kg/m"
            )


def screen_data_explorer():
    with st.container():
        st.markdown("### Structural Vibration Repository & Sensor Data Explorer")
        st.caption(
            "Inspect, filter, or export synthesized sparse vibration time histories."
        )

        t_filter, t_upload, t_export = st.tabs(
            [
                "Historical Runs Database",
                "Transient Waveform Inspector",
                "Export / Import Schema",
            ]
        )

        with t_filter:
            records = st.session_state.database_records
            df = pd.DataFrame(records)

            col_f1, col_f2 = st.columns(2)
            state_filt = col_f1.multiselect(
                "Filter by Health State",
                options=["Healthy", "Damaged"],
                default=["Healthy", "Damaged"],
            )
            stat_filt = col_f2.multiselect(
                "Filter by Verification Status",
                options=["Verified", "Processed"],
                default=["Verified", "Processed"],
            )

            filtered_df = df[
                df["state"].isin(state_filt) & df["status"].isin(stat_filt)
            ]
            st.dataframe(
                filtered_df, width="stretch", hide_index=True
            )

        with t_upload:
            st.markdown("##### Synthesized Sparse Accelerometer Records")
            st.caption(
                "Preview a damped two-mode vibration trace generated from the selected case's modal frequencies."
            )
            c_wave1, c_wave2 = st.columns([1, 2])

            with c_wave1:
                case_selected = st.selectbox(
                    "Select Case Dataset",
                    options=[r["case_id"] for r in records],
                )
                sampling_rate = st.selectbox(
                    "Sampling Rate (Hz)", [1000, 2000, 5000], index=1
                )
                duration = st.slider(
                    "Record Duration (s)", 0.5, 3.0, 1.0, step=0.5
                )

            with c_wave2:
                selected_record = next(
                    record
                    for record in records
                    if record["case_id"] == case_selected
                )
                mode_1_hz = float(selected_record.get("fn_mode1_hz") or 6.449)
                mode_2_hz = float(selected_record.get("fn_mode2_hz") or 40.417)
                t = np.arange(0, duration, 1 / sampling_rate)
                fig_acc = go.Figure()
                colors = ["#818cf8", "#10b981", "#f59e0b"]
                waveform_data = {"time_s": t}

                for idx, loc in enumerate(st.session_state.sensor_locations):
                    acc_signal = (
                        np.sin(2 * np.pi * mode_1_hz * t)
                        * np.exp(-1.5 * t)
                        * np.sin((idx + 1) * np.pi * loc)
                    ) + (
                        0.3
                        * np.sin(2 * np.pi * mode_2_hz * t)
                        * np.exp(-3.0 * t)
                        * np.sin(2 * (idx + 1) * np.pi * loc)
                    )
                    waveform_data[f"sensor_{idx + 1}_acceleration_m_s2"] = (
                        acc_signal
                    )
                    fig_acc.add_trace(
                        go.Scatter(
                            x=t,
                            y=acc_signal,
                            mode="lines",
                            name=f"Acc S{idx+1} (x={loc:.2f}L)",
                            line=dict(width=1.2, color=colors[idx]),
                        )
                    )

                fig_acc.update_xaxes(title_text="Time t (seconds)")
                fig_acc.update_yaxes(title_text="Acceleration a(t) [m/s²]")
                fig_acc = clean_plot_layout(fig_acc, height=270)
                st.plotly_chart(
                    fig_acc,
                    width="stretch",
                    config={"displayModeBar": False},
                )
                st.download_button(
                    "Download waveform (CSV)",
                    data=pd.DataFrame(waveform_data).to_csv(index=False),
                    file_name=f"{case_selected.lower()}_waveform.csv",
                    mime="text/csv",
                    key="download_waveform",
                )

        with t_export:
            st.markdown("##### Data Exchange Pipeline")
            st.caption(
                "Export structured vibration datasets compliant with the PINN training pipeline."
            )
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                json_str = json.dumps(
                    st.session_state.database_records, indent=2
                )
                st.download_button(
                    "Download Database (JSON)",
                    data=json_str,
                    file_name="pinn_damage_database.json",
                    mime="application/json",
                )
            with col_exp2:
                csv_data = pd.DataFrame(
                    st.session_state.database_records
                ).to_csv(index=False)
                st.download_button(
                    "Download Summary Table (CSV)",
                    data=csv_data,
                    file_name="pinn_damage_summary.csv",
                    mime="text/csv",
                )
            st.markdown("##### Import records")
            st.caption(
                "Add JSON or CSV records using the exported schema. Case IDs must be unique; health state and status must match the supported values."
            )
            upload = st.file_uploader(
                "Choose a database file",
                type=["json", "csv"],
                key="database_upload",
            )
            if upload is not None and st.button(
                "Validate and import records",
                type="primary",
                key="import_database_records",
            ):
                try:
                    imported_records = parse_records_upload(upload)
                except (
                    ValueError,
                    UnicodeDecodeError,
                    pd.errors.ParserError,
                    pd.errors.EmptyDataError,
                ) as exc:
                    st.error(f"Could not import records: {exc}")
                else:
                    st.session_state.database_records.extend(imported_records)
                    st.success(
                        f"Imported {len(imported_records)} record(s) successfully."
                    )


def screen_ansys_results():
    with st.container():
        st.markdown(
            "### ANSYS FEA Simulation & Theoretical Modal Verification"
        )
        st.caption(
            "Reference modal benchmarks and a notch-sweep dataset for comparing theoretical and finite-element behavior."
        )

        col_top1, col_top2 = st.columns([1.1, 0.9])

        with col_top1:
            st.markdown(
                "##### Reference Model Comparison (Theory vs Line FE vs Solid FE)"
            )
            st.dataframe(
                st.session_state.ansys_table,
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Reference values are supplied as illustrative benchmark data; they are not generated by a live ANSYS solver."
            )

        with col_top2:
            st.markdown("##### Modal Agreement Chart")
            df_fe = st.session_state.ansys_table
            fig_bar = go.Figure()
            fig_bar.add_trace(
                go.Bar(
                    x=[f"Mode {m}" for m in df_fe["Mode"]],
                    y=df_fe["Theory (Hz)"],
                    name="Theory",
                    marker_color="#818cf8",
                )
            )
            fig_bar.add_trace(
                go.Bar(
                    x=[f"Mode {m}" for m in df_fe["Mode"]],
                    y=df_fe["ANSYS Solid FE (Hz)"],
                    name="ANSYS Solid FE",
                    marker_color="#10b981",
                )
            )
            fig_bar = clean_plot_layout(fig_bar, height=220)
            fig_bar.update_layout(barmode="group")
            st.plotly_chart(
                fig_bar,
                width="stretch",
                config={"displayModeBar": False},
            )

        st.markdown(
            "##### Reference Notch Sweep: Frequency Shift Matrix (Δf / f_healthy %)"
        )
        st.caption(
            "Sweep values are included as illustrative reference data, not computed by a live finite-element run."
        )

        sweep_data = {
            "Damage Location (ξ)": [
                "0.25 L",
                "0.25 L",
                "0.25 L",
                "0.50 L",
                "0.50 L",
                "0.50 L",
                "0.75 L",
                "0.75 L",
                "0.75 L",
            ],
            "Notch Depth (mm)": [
                0.5,
                1.0,
                1.5,
                0.5,
                1.0,
                1.5,
                0.5,
                1.0,
                1.5,
            ],
            "Thickness Loss (%)": ["10%", "20%", "30%"] * 3,
            "Mode 1 Shift (%)": [
                -0.12,
                -0.45,
                -1.05,
                -0.08,
                -0.29,
                -0.68,
                -0.02,
                -0.07,
                -0.18,
            ],
            "Mode 2 Shift (%)": [
                -0.04,
                -0.15,
                -0.34,
                -0.14,
                -0.51,
                -1.18,
                -0.09,
                -0.31,
                -0.72,
            ],
            "Mode 3 Shift (%)": [
                -0.15,
                -0.54,
                -1.22,
                -0.01,
                -0.04,
                -0.09,
                -0.13,
                -0.48,
                -1.10,
            ],
        }
        df_sweep = pd.DataFrame(sweep_data)
        st.dataframe(df_sweep, width="stretch", hide_index=True)


def screen_pinn_analysis():
    with st.container():
        st.markdown("### Inverse PINN Optimization & Damage Localization")
        st.caption(
            "Explore how damage location, severity, and optimization settings affect an illustrative inverse estimate."
        )

        col_setup, col_result = st.columns([1, 1.2])

        with col_setup:
            st.markdown("##### 1. Target Damage Specification")
            true_xi = st.slider(
                "Target Damage Location ξ (x/L)", 0.15, 0.85, 0.35, 0.05
            )
            true_d = st.slider(
                "Target Stiffness Loss Severity d", 0.05, 0.40, 0.20, 0.05
            )

            st.markdown("##### 2. Optimization Weights")
            st.caption(
                "The controls tune a synthetic demo estimator; this app does not train a neural network."
            )
            colloc_pts = st.select_slider(
                "Collocation Points (N_f)",
                options=[2000, 5000, 10000, 20000],
                value=5000,
            )
            w_physics = st.number_input(
                "Physics Loss Weight (α_pde)",
                min_value=0.1,
                value=1.0,
                step=0.1,
            )
            w_acc = st.number_input(
                "Data Acceleration Weight (α_acc)",
                min_value=1.0,
                value=20.0,
                step=1.0,
            )

            run_training = st.button(
                "Run demo estimator", type="primary"
            )

        with col_result:
            if run_training:
                with st.spinner("Generating a synthetic inverse estimate..."):
                    location_noise = (
                        0.008
                        * np.sqrt(5000 / colloc_pts)
                        * (20.0 / w_acc) ** 0.15
                        * np.sqrt(w_physics)
                    )
                    severity_noise = (
                        0.009
                        * np.sqrt(5000 / colloc_pts)
                        * (20.0 / w_acc) ** 0.12
                        * np.sqrt(w_physics)
                    )
                    rng = np.random.default_rng()
                    pred_xi = float(
                        np.clip(
                            true_xi + rng.normal(0, location_noise),
                            0.05,
                            0.95,
                        )
                    )
                    pred_d = float(
                        np.clip(
                            true_d + rng.normal(0, severity_noise),
                            0.01,
                            0.50,
                        )
                    )
                    loc_error = abs(pred_xi - true_xi) / true_xi * 100.0

                    now = datetime.now()
                    run_id = (
                        f"RUN-{now.strftime('%Y%m%d-%H%M%S')}-"
                        f"{len(st.session_state.pinn_runs) + 1:03d}"
                    )
                    result = {
                        "run_id": run_id,
                        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                        "true_xi": true_xi,
                        "pred_xi": round(pred_xi, 4),
                        "true_d": true_d,
                        "pred_d": round(pred_d, 4),
                        "loc_error_pct": round(loc_error, 2),
                        "collocation_points": colloc_pts,
                        "physics_weight": w_physics,
                        "acceleration_weight": w_acc,
                    }
                    st.session_state.pinn_runs.append(result)
                    st.session_state.last_pinn_result = result

            result = st.session_state.last_pinn_result
            if result:
                st.success(f"Demo estimate ready · `{result['run_id']}`")
                st.caption(
                    "Synthetic result for interface demonstration only—not a validated PINN prediction."
                )

                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Location ξ", f"{result['pred_xi']:.3f} L")
                r2.metric("Predicted Severity d", f"{result['pred_d']:.1%}")
                r3.metric(
                    "Location Error",
                    f"{result['loc_error_pct']:.2f}%",
                    delta_color="inverse",
                )

                x_space = np.linspace(0, 1, 200)
                sigma = 0.04
                true_profile = 1.0 - result["true_d"] * np.exp(
                    -(((x_space - result["true_xi"]) / sigma) ** 2)
                )
                pred_profile = 1.0 - result["pred_d"] * np.exp(
                    -(((x_space - result["pred_xi"]) / sigma) ** 2)
                )

                fig_stiff = go.Figure()
                fig_stiff.add_trace(
                    go.Scatter(
                        x=x_space,
                        y=true_profile,
                        mode="lines",
                        name="Ground Truth EI(x)/EI₀",
                        line=dict(color="#64748b", dash="dash"),
                    )
                )
                fig_stiff.add_trace(
                    go.Scatter(
                        x=x_space,
                        y=pred_profile,
                        mode="lines",
                        name="PINN Reconstructed EI(x)/EI₀",
                        line=dict(color="#6366f1", width=2.5),
                    )
                )
                fig_stiff.update_xaxes(
                    title_text="Normalized Beam Length x/L"
                )
                fig_stiff.update_yaxes(
                    title_text="Bending Stiffness Ratio", range=[0.5, 1.05]
                )
                fig_stiff = clean_plot_layout(fig_stiff, height=260)
                st.plotly_chart(
                    fig_stiff,
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.info(
                    "Choose demonstration parameters on the left and run the estimator to see a synthetic location and severity estimate."
                )


def screen_history():
    with st.container():
        st.markdown("### Execution History & Parameter Recovery Logs")
        st.caption(
            "Traceability log of inverse PINN optimizations and parameter recovery checks."
        )

        runs = st.session_state.pinn_runs

        if not runs:
            st.info(
                "No demo runs yet. Run the synthetic estimator in the PINN Analysis tab to create a history entry."
            )
        else:
            df_runs = pd.DataFrame(runs)

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Inversions", len(df_runs))
            m2.metric(
                "Mean Localization Error",
                f"{df_runs['loc_error_pct'].mean():.2f}%",
            )
            m3.metric(
                "Max Severity Identified",
                f"{df_runs['pred_d'].max() * 100:.1f}%",
            )

            st.dataframe(df_runs, width="stretch", hide_index=True)

            h_col1, h_col2 = st.columns([1, 5])
            h_col1.download_button(
                "Download run history",
                data=df_runs.to_csv(index=False),
                file_name="pinn_demo_run_history.csv",
                mime="text/csv",
            )
            if h_col2.button("Clear run history", key="clear_pinn_history"):
                st.session_state.pinn_runs = []
                st.session_state.last_pinn_result = None
                st.rerun()

            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Scatter(
                    x=df_runs["true_xi"],
                    y=df_runs["pred_xi"],
                    mode="markers",
                    marker=dict(size=9, color="#10b981"),
                    name="Identified Runs",
                )
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=[0.1, 0.9],
                    y=[0.1, 0.9],
                    mode="lines",
                    line=dict(color="#475569", dash="dot"),
                    name="Ideal Parity",
                )
            )
            fig_hist.update_xaxes(title_text="Target Location ξ")
            fig_hist.update_yaxes(title_text="Predicted Location ξ")
            fig_hist = clean_plot_layout(fig_hist, height=270)
            st.plotly_chart(
                fig_hist,
                width="stretch",
                config={"displayModeBar": False},
            )


# ==============================================================================
# 5. NAVIGATION SHELL & ENTRYPOINT
# ==============================================================================


def main():
    with st.sidebar:
        st.markdown(
            """
            <div style="padding-bottom: 14px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <div style="width: 10px; height: 10px; background: #6366f1; border-radius: 50%; box-shadow: 0 0 10px #6366f1;"></div>
                    <h3 style="margin: 0; font-weight: 700; color: #f8fafc; font-size: 1.15rem; letter-spacing: -0.02em;">PINN-SHM</h3>
                </div>
                <span style="font-size: 0.72rem; color: #64748b; letter-spacing: 0.05em; text-transform: uppercase; margin-top: 4px; display: block;">
                    Inverse Structural Intelligence
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        screens = {
            "📊 Dashboard": screen_dashboard,
            "📐 Beam Setup": screen_beam_setup,
            "🗃️ Data Explorer": screen_data_explorer,
            "🔬 ANSYS Results": screen_ansys_results,
            "🧠 PINN Analysis": screen_pinn_analysis,
            "📜 History": screen_history,
        }

        selected_screen = st.radio(
            "Navigation Menu",
            options=list(screens.keys()),
            label_visibility="collapsed",
        )

        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
        st.caption(
            "Synthetic demo data · update the beam parameters to match your specimen."
        )

    render_page_header(selected_screen.split(" ", 1)[-1])
    screens[selected_screen]()


if __name__ == "__main__":
    main()