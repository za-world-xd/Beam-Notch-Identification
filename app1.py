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
from decimal import Decimal
from html import escape
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ==============================================================================
# 1. DESIGN SYSTEM & REFINED INTERACTIVE CSS
# ==============================================================================

st.set_page_config(
    page_title="Cantilever Notch Identification Studio",
    layout="wide",
    initial_sidebar_state="auto",
)

THEME_CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap");

:root {
    color-scheme: dark;
    --bg-canvas: #09090b;
    --bg-surface-1: #111114;
    --bg-surface-2: #18181b;
    --bg-surface-3: #222226;
    --bg-panel: #121215;
    --bg-control: #141417;
    --border-default: rgba(255, 255, 255, 0.08);
    --border-hover: rgba(255, 255, 255, 0.18);
    --accent: #5e6ad2;
    --accent-hover: #707ce0;
    --accent-active: #4c56b8;
    --focus-ring: 0 0 0 2px #09090b, 0 0 0 4px rgba(94, 106, 210, 0.55);
    --text-primary: #fafafa;
    --text-secondary: #a1a1aa;
    --text-muted: #71717a;
    --healthy: #34d399;
    --healthy-fill: rgba(16, 185, 129, 0.10);
    --healthy-border: rgba(16, 185, 129, 0.25);
    --warning: #fbbf24;
    --warning-fill: rgba(245, 158, 11, 0.10);
    --warning-border: rgba(245, 158, 11, 0.25);
    --font-ui: "Inter", "Plus Jakarta Sans", -apple-system, "Segoe UI", sans-serif;
    --font-data: "JetBrains Mono", Consolas, monospace;
    --interaction: 140ms cubic-bezier(0.2, 0, 0, 1);
}

.stApp, [data-testid="stHeader"] {
    background: var(--bg-canvas);
    color: var(--text-primary);
}
.stApp, .stApp :is(h1, h2, h3, h4, h5, h6, p, label, button, input) {
    font-family: var(--font-ui);
}
.stApp :is(h1, h2, h3, h4, h5, h6, label) { color: var(--text-primary); }
.stApp :is(h1, h2, h3, h4, h5, h6) { font-weight: 600; }
.stApp :is([data-testid="stCaptionContainer"], [data-testid="stImageCaption"], figcaption),
.stApp :is([data-testid="stCaptionContainer"], [data-testid="stImageCaption"], figcaption) :is(p, small) {
    color: var(--text-secondary);
    opacity: 1;
}
[data-testid="stMainBlockContainer"] {
    max-width: 96rem;
    padding: 3.5rem clamp(1rem, 3vw, 2.75rem) 2.5rem;
}
[data-testid="stMain"] [data-testid="stColumn"] { min-width: 0; }
[data-testid="stMain"] [data-testid="stHorizontalBlock"] { gap: 0.875rem; }
[data-testid="stMain"] :is([data-testid="stPlotlyChart"], [data-testid="stDataFrame"]) {
    max-width: 100%;
}
[data-testid="stHeader"] button, [data-testid="stSidebarHeader"] button,
:is([data-testid="stHeader"], [data-testid="stSidebarHeader"]) [data-testid="stIconMaterial"] {
    color: var(--text-secondary);
}
[data-testid="stHeader"] button:hover, [data-testid="stSidebarHeader"] button:hover {
    color: var(--text-primary);
    background: var(--bg-surface-2);
}

.workspace-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.875rem 1.5rem;
    padding-bottom: 1.25rem;
    border-bottom: 1px solid var(--border-default);
}
.workspace-header .breadcrumb {
    color: var(--text-secondary);
    font-size: 0.75rem;
}
.breadcrumb span { color: var(--text-muted); margin-inline: 0.35rem; }
.workspace-header h1 {
    padding: 0;
    margin: 0.35rem 0 0.2rem;
    font-size: 1.35rem;
    letter-spacing: -0.03em;
}
.workspace-header p {
    margin: 0;
    color: var(--text-secondary);
    font-size: 0.82rem;
}
.workspace-status {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 0.55rem;
    border: 1px solid var(--warning-border);
    border-radius: 6px;
    background: var(--warning-fill);
    color: var(--warning);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.045em;
}
.workspace-status--report {
    border-color: var(--healthy-border);
    background: var(--healthy-fill);
    color: var(--healthy);
}
.workspace-status span {
    width: 6px;
    height: 6px;
    flex: none;
    border-radius: 50%;
    background: var(--healthy);
}

[class*="st-key-panel-"][data-testid="stVerticalBlock"] {
    height: 100%;
    min-width: 0;
    padding: 1rem;
    gap: 0.75rem;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    background: var(--bg-panel);
}
.stApp [data-testid="stMarkdownContainer"] h2 {
    padding: 0;
    font-size: 1rem;
    line-height: 1.35;
    letter-spacing: -0.015em;
}
.metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.875rem; }
.metric-card, [data-testid="stMetric"] {
    min-width: 0;
    height: 100%;
    padding: 16px 18px;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    background: var(--bg-control);
}
.metric-label, .stApp [data-testid="stMetricLabel"] p {
    color: var(--text-secondary);
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.045em;
    text-transform: uppercase;
}
.metric-value, [data-testid="stMetricValue"], [data-testid="stMetricDelta"],
.system-values, [data-testid="stSlider"] [role="slider"],
.stApp [data-testid="stNumberInput"] input, .stApp code {
    font-family: var(--font-data);
    font-variant-numeric: tabular-nums;
}
.metric-value, [data-testid="stMetricValue"] {
    color: var(--text-primary);
    font-size: 1.6rem;
    line-height: 1.35;
    overflow-wrap: anywhere;
}
.metric-value--compact { font-size: 1.23rem; }
.metric-note {
    margin-top: 0.25rem;
    color: var(--text-secondary);
    font-size: 0.75rem;
    overflow-wrap: anywhere;
}
[data-testid="stMetricValue"] > div { overflow: visible; white-space: normal; }

.stApp button:is([kind="primary"], [kind="secondary"]),
[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stTabs"] [role="tab"],
.stApp [data-baseweb="input"], .stApp [data-baseweb="select"] > div:first-child,
.stApp details {
    transition: background-color var(--interaction), color var(--interaction),
        border-color var(--interaction), box-shadow var(--interaction), transform var(--interaction);
}
.stApp button:is([kind="primary"], [kind="secondary"]) {
    min-height: 2.75rem;
    padding-inline: 0.85rem;
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 500;
}
.stApp button:is([kind="primary"], [kind="secondary"]) p {
    color: inherit;
    font-size: inherit;
    font-weight: inherit;
}
.stApp button[kind="primary"] {
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: var(--accent);
    color: #fff;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.15);
}
.stApp button[kind="primary"]:hover:not(:disabled) {
    background: var(--accent-hover);
    box-shadow: 0 2px 12px rgba(94, 106, 210, 0.35);
}
.stApp button[kind="primary"]:active:not(:disabled) {
    transform: scale(0.985);
    background: var(--accent-active);
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.35);
}
.stApp button[kind="secondary"] {
    border: 1px solid rgba(255, 255, 255, 0.10);
    background: var(--bg-surface-2);
    color: #e4e4e7;
}
.stApp button[kind="secondary"]:hover:not(:disabled) {
    border-color: rgba(255, 255, 255, 0.22);
    background: var(--bg-surface-3);
    color: #fff;
}
.stApp button[kind="secondary"]:active:not(:disabled) {
    transform: scale(0.985);
    border-color: rgba(255, 255, 255, 0.14);
    background: var(--bg-control);
}
.stApp button:is([kind="primary"], [kind="secondary"]):disabled { opacity: 0.5; }

[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background: var(--bg-surface-1);
    color: var(--text-primary);
}
[data-testid="stSidebar"] { border-right: 1px solid var(--border-default); }
[data-testid="stSidebarContent"] { display: flex; flex-direction: column; }
[data-testid="stSidebarUserContent"] {
    display: flex;
    flex: 1;
    flex-direction: column;
    padding-bottom: 1.5rem;
}
[data-testid="stSidebarUserContent"] > div { display: flex; flex: 1; flex-direction: column; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { flex: 1; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > :last-child {
    margin-top: auto;
}
.sidebar-brand { padding: 0 0.35rem 0.65rem; border-bottom: 1px solid var(--border-default); }
.brand-name { color: var(--text-primary); font-size: 1.05rem; font-weight: 600; letter-spacing: -0.03em; }
.brand-description, .system-label { color: var(--text-secondary); font-size: 0.73rem; }
.sidebar-system { padding: 0.9rem 0.35rem 0; border-top: 1px solid var(--border-default); }
.system-values { margin-top: 0.25rem; color: var(--text-primary); font-size: 0.76rem; }
[data-testid="stSidebar"] :is([data-testid="stRadio"], [role="radiogroup"]),
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]) {
    width: 100%;
}
[data-testid="stSidebar"] [role="radiogroup"] { align-items: stretch; gap: 0.25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    position: relative;
    width: 100%;
    min-height: 2.75rem;
    margin: 0;
    padding: 8px 12px;
    border: 1px solid transparent;
    border-radius: 6px;
    background: transparent;
    color: var(--text-secondary);
    cursor: pointer;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > :not([data-testid="stMarkdownContainer"]) {
    display: none;
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: inherit;
    font-size: 0.84rem;
    font-weight: 500;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: var(--bg-surface-2);
    color: var(--text-primary);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    border-color: rgba(255, 255, 255, 0.10);
    background: #1c1c22;
    color: #fff;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)::before {
    position: absolute;
    inset: 8px auto 8px 0;
    width: 2px;
    border-radius: 2px;
    background: var(--accent);
    content: "";
}
[data-testid="stSidebar"] [role="radiogroup"] label:active {
    transform: scale(0.99);
    background: var(--bg-surface-3);
}

.stApp :is([data-testid="stNumberInput"], [data-testid="stSelectbox"], [data-testid="stMultiSelect"])
    :is([data-baseweb="input"], [data-baseweb="select"] > div:first-child) {
    min-height: 2.75rem;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 6px;
    background: var(--bg-control);
    color: var(--text-primary);
}
.stApp [data-baseweb="base-input"], .stApp [data-baseweb="input"] input {
    background: transparent;
    color: var(--text-primary);
}
.stApp [data-baseweb="select"] input, .stApp [data-baseweb="select"] svg { color: var(--text-primary); }
.stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] {
    border: 1px solid var(--border-hover);
    border-radius: 4px;
    background: var(--bg-surface-3);
    color: var(--text-primary);
}
.stApp [data-testid="stNumberInput"] button {
    background: var(--bg-control);
    color: var(--text-secondary);
}
.stApp [data-testid="stNumberInput"] button:hover:not(:disabled) {
    background: var(--bg-surface-3);
    color: var(--text-primary);
}
.stApp [data-testid="stSlider"] [role="slider"] { background-color: var(--accent); }
.stApp [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
.stApp [data-testid="stSlider"] [data-testid="stTickBar"] {
    color: var(--text-secondary);
    font-family: var(--font-data);
    font-variant-numeric: tabular-nums;
}
.stApp [data-testid="stSlider"] [data-testid="stSliderThumbValue"] { white-space: nowrap; }
.stApp [data-testid="stTabs"] [role="tablist"] {
    gap: 0.375rem;
    border-bottom: 1px solid var(--border-default);
}
.stApp [data-testid="stTabs"] [role="tab"] {
    min-height: 2.75rem;
    border-radius: 0;
    color: var(--text-secondary);
}
.stApp [data-testid="stTabs"] [role="tab"]:hover,
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: var(--text-primary); }
.stApp [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    height: 2px;
    background: var(--accent);
}
.stApp details, [data-testid="stFileUploaderDropzone"] {
    border: 1px solid var(--border-default);
    border-radius: 6px;
    background: var(--bg-control);
    color: var(--text-primary);
}
.stApp details:hover, [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--border-hover); }
[data-testid="stFileUploaderDropzone"] :is(small, span) { color: var(--text-secondary); }
.stApp [data-testid="stAlertContainer"] {
    border: 1px solid var(--border-default);
    background: var(--bg-surface-2);
    color: var(--text-primary);
}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
    border-color: var(--healthy-border);
    background: var(--healthy-fill);
    color: var(--healthy);
}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
    border-color: rgba(248, 113, 113, 0.35);
    background: #2a161a;
    color: #fca5a5;
}

[data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] { color: var(--text-primary); }
[data-testid="stDataFrame"] [class^="gdg-"] {
    --gdg-font-family: var(--font-data) !important;
    --gdg-bg-cell: var(--bg-surface-2) !important;
    --gdg-bg-cell-medium: var(--bg-control) !important;
    --gdg-bg-header: var(--bg-surface-1) !important;
    --gdg-bg-header-hovered: var(--bg-surface-3) !important;
    --gdg-text-dark: var(--text-primary) !important;
    --gdg-text-medium: var(--text-secondary) !important;
    --gdg-text-light: var(--text-secondary) !important;
    --gdg-text-header: var(--text-secondary) !important;
    --gdg-border-color: var(--border-default) !important;
}
.stApp :is(button, summary, [role="slider"]):focus-visible,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
    outline: 2px solid transparent;
    box-shadow: var(--focus-ring);
}
.stApp :is([data-testid="stNumberInput"], [data-testid="stSelectbox"], [data-testid="stMultiSelect"])
    :is([data-baseweb="input"], [data-baseweb="select"] > div:first-child):focus-within {
    border-color: var(--accent);
    box-shadow: var(--focus-ring);
}


.evidence-badge {
    display: inline-block;
    padding: 0.15rem 0.42rem;
    border: 1px solid;
    border-radius: 5px;
    font-family: var(--font-ui);
    font-size: 0.76rem;
    font-weight: 600;
    white-space: nowrap;
}
.evidence-badge--green { color: var(--healthy); background: var(--healthy-fill); border-color: var(--healthy-border); }
.evidence-badge--amber { color: var(--warning); background: var(--warning-fill); border-color: var(--warning-border); }
.evidence-badge--blue { color: #60a5fa; background: rgba(59, 130, 246, 0.10); border-color: rgba(59, 130, 246, 0.25); }
.evidence-badge--red { color: #f87171; background: rgba(239, 68, 68, 0.10); border-color: rgba(239, 68, 68, 0.25); }
.evidence-table {
    max-width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border-default);
    border-radius: 6px;
    background: var(--bg-control);
}
.evidence-table:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.evidence-table table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-data);
    font-variant-numeric: tabular-nums;
    font-size: 0.76rem;
    white-space: nowrap;
}
.evidence-table :is(th, td) { padding: 0.62rem 0.75rem; text-align: left; }
.evidence-table th { color: var(--text-secondary); background: var(--bg-surface-1); font-weight: 500; }
.evidence-table td { color: var(--text-primary); border-top: 1px solid var(--border-default); }
.validation-pulses {
    display: flex;
    gap: 0.8rem;
    flex-wrap: wrap;
    font-family: var(--font-data);
    font-variant-numeric: tabular-nums;
}

@media (max-width: 64rem) {
    .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([class*="st-key-panel-"]) {
        flex-wrap: wrap;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([class*="st-key-panel-"])
        > [data-testid="stColumn"] { flex: 1 1 25rem; width: auto; }
}
@media (max-width: 42rem) {
    [data-testid="stMainBlockContainer"] { padding: 3.75rem 1rem 1.25rem; }
    [data-testid="stSidebar"] { max-width: min(19rem, calc(100vw - 2.75rem)); }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex: 1 1 100%;
        width: 100%;
    }
    .metric-card, [class*="st-key-panel-"][data-testid="stVerticalBlock"] { padding: 0.75rem; }
    .metric-label { letter-spacing: 0.025em; }
}
@media (max-width: 22rem) {
    .metric-grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
    .stApp { --interaction: 0ms; }
    .stApp button:active:not(:disabled),
    [data-testid="stSidebar"] [role="radiogroup"] label:active { transform: none; }
}
@media (forced-colors: active) {
    .stApp :is(button, summary, [role="slider"]):focus-visible,
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
        outline: 2px solid Highlight;
    }
}
</style>
"""

st.html(THEME_CSS)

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


PLOT_PRIMARY = "#5e6ad2"
PLOT_HEALTHY = "#10b981"
PLOT_DAMAGE = "#f59e0b"
PLOT_REFERENCE = "#71717a"
PLOT_DATA_FONT = "JetBrains Mono, Consolas, monospace"


def clean_plot_layout(fig: go.Figure, height: int = 340) -> go.Figure:
    panel_color = "#121215"
    axis_line = "rgba(255, 255, 255, 0.12)"
    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(l=8, r=10, t=12, b=10),
        template="plotly_dark",
        paper_bgcolor=panel_color,
        plot_bgcolor=panel_color,
        font=dict(family="Inter, Segoe UI, sans-serif", size=11, color="#a1a1aa"),
        legend=dict(
            orientation="h", x=0, y=-0.28, yanchor="top",
            font=dict(family=PLOT_DATA_FONT, size=10),
        ),
        hoverlabel=dict(
            bgcolor="#222226", bordercolor="rgba(255, 255, 255, 0.18)",
            font=dict(family=PLOT_DATA_FONT, size=12, color="#fafafa"),
        ),
    )
    axis_style = dict(
        automargin=True,
        gridcolor="rgba(255, 255, 255, 0.04)",
        zerolinecolor=axis_line,
        linecolor=axis_line,
        showline=True,
        tickfont=dict(family=PLOT_DATA_FONT, size=10, color="#71717a"),
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def render_metric_card(label: str, value: str, note: str) -> str:
    value_class = "metric-value metric-value--compact" if len(value) > 14 else "metric-value"
    return f"""
        <div class="metric-card">
            <div class="metric-label">{escape(label)}</div>
            <div class="{value_class}">{escape(value)}</div>
            <div class="metric-note">{escape(note)}</div>
        </div>
    """


def render_dataframe(frame: pd.DataFrame, *, report_precision: bool = False) -> None:
    # The native grid scrolls horizontally while retaining full monospace headers.
    minimum_widths = {"case_id": 120, "specimen": 205, "timestamp": 185}
    columns = {
        name: st.column_config.Column(
            width=max(minimum_widths.get(name, 96), len(str(name)) * 9 + 30)
        )
        for name in frame.columns
    }
    if report_precision:
        for name in frame.select_dtypes(include="floating"):
            precision = max(
                (-Decimal(str(value)).as_tuple().exponent for value in frame[name].dropna()),
                default=0,
            )
            columns[name] = st.column_config.NumberColumn(
                width=columns[name]["width"], format=f"%.{precision}f"
            )
    st.dataframe(frame, width="stretch", hide_index=True, column_config=columns)


# Tables 3–20 from the final report. Page references are PDF viewer pages.
REPORT_TABLES = {
    3: (
        "Beam dimensions and section properties", "17",
        ("Quantity", "Reported value", "Description"),
        (
            ("L", "0.800 m", "Length"),
            ("b", "0.025 m", "Width"),
            ("h", "0.005 m", "Thickness"),
            ("E", "205 GPa", "Young’s modulus (§3.2)"),
            ("ρ", "7,850 kg/m³", "Steel density"),
            ("A", "0.000125 m²", "Cross-sectional area"),
            ("μ", "0.98125 kg/m", "Mass per unit length"),
            ("I", "2.60417 × 10⁻¹⁰ m⁴", "Second moment of area"),
            ("D", "53.3854 N·m²", "Flexural rigidity"),
        ),
    ),
    4: (
        "Intact-beam natural frequencies", "20",
        ("Bending mode", "Root λ", "Ideal beam (Hz)", "Instrumented ANSYS (Hz)"),
        (
            (1, 1.875104, 6.4493, 6.4155),
            (2, 4.694091, 40.4171, 40.3172),
            (3, 7.854757, 113.1689, 113.1705),
            (4, 10.995541, 221.7659, 220.8134),
            (5, 14.137168, 366.5950, 365.5050),
        ),
    ),
    5: (
        "Sensor locations and roles", "23",
        ("Sensor", "Distance from clamp (mm)", "Role"),
        (
            ("S1", 80, "Fit notch location and depth"),
            ("S2", 400, "Fit notch location and depth"),
            ("S3", 640, "Fit notch location and depth"),
            ("R", 720, "Validate predicted acceleration"),
        ),
    ),
    6: (
        "Mesh refinement at the 350 mm notch", "25",
        (
            "Depth (mm)", "Coarse elements", "Fine elements", "Coarse nodes",
            "Fine nodes", "Maximum frequency change (%)",
        ),
        (
            (1.125, 10336, 18240, 52381, 92683, 0.00350),
            (1.875, 10336, 18224, 52381, 92621, 0.00548),
        ),
    ),
    7: (
        "Vertical bending mode selection", "27",
        ("ANSYS mode", "Frequency (Hz)", "Vertical fraction (%)", "Bending mode retained"),
        (
            (1, 6.3882, "99.995", "1"),
            (2, 31.9599, "< 0.001", "—"),
            (3, 39.9108, "99.959", "2"),
            (4, 112.9118, "99.680", "3"),
            (5, 199.5111, "< 0.001", "—"),
            (6, 219.2791, "99.968", "4"),
            (7, 362.9682, "99.740", "5"),
            (8, 364.6100, "< 0.001", "—"),
        ),
    ),
    8: (
        "Modal amplitude ratios for the intact beam", "28",
        ("Bending mode", "Frequency (Hz)", "Amplitude ratio (80 ms / 1 ms)"),
        (
            (1, 6.415, 64.10),
            (2, 40.317, 2.746),
            (3, 113.170, 0.3969),
            (4, 220.813, 0.02727),
            (5, 365.505, 0.03656),
        ),
    ),
    9: (
        "First retained sample for the 350 mm × 1.875 mm notch", "30",
        ("Pulse (ms)", "Solver time (ms)", "S1 (m/s²)", "S2 (m/s²)", "S3 (m/s²)", "R (m/s²)"),
        ((1, 1.4, -1.451, -2.135, 5.192, 1.160), (80, 80.4, -0.101, -2.941, -4.926, -4.987)),
    ),
    10: (
        "Change in acceleration between solver steps", "32",
        ("Coarse step (µs)", "Fine step (µs)", "Intact beam (%)", "Notched beam (%)"),
        (
            (200, 100, 135.45, 135.57),
            (100, 50, 61.15, 61.00),
            (50, 25, 17.81, 17.78),
            (25, 12.5, 5.29, 5.29),
            (12.5, 6.25, 1.752, 1.750),
            (6.25, 3.125, 0.666, 0.665),
        ),
    ),
    11: (
        "Intact-beam acceleration reconstruction error", "32",
        ("Pulse (ms)", "End-of-step acceleration error (%)", "Consecutive-step average error (%)"),
        ((1, 0.33175, 0.003351), (80, 0.15081, 0.001523)),
    ),
    12: (
        "Rotational flexibility calibration points", "33",
        ("Notch depth (mm)", "Fitted flexibility η"),
        ((0.00, 0), (0.75, 0.002112), (1.50, 0.007673), (2.25, 0.020076)),
    ),
    13: (
        "Classification counts by estimation study", "44",
        ("Outcome", "Frequency-based study", "PINN study"),
        (
            ("Resolved damage", 44, 12),
            ("Ambiguous damage", 22, 6),
            ("Intact beam", 11, 3),
            ("Total trials", 77, 21),
        ),
    ),
    14: (
        "Frequency changes for the 350 mm × 1.875 mm notch", "47",
        ("Bending mode", "Intact ANSYS (Hz)", "Notched ANSYS (Hz)", "Fitted at 1% noise (Hz)", "Decrease (%)"),
        (
            (1, 6.41546, 6.38822, 6.38814, 0.425),
            (2, 40.31717, 39.91084, 39.91073, 1.008),
            (3, 113.17045, 112.91180, 112.91240, 0.229),
            (4, 220.81337, 219.27912, 219.27914, 0.695),
            (5, 365.50497, 362.96823, 362.96818, 0.694),
        ),
    ),
    15: (
        "Frequency-fit candidates for the shallow 350 mm notch", "49",
        ("Candidate", "Notch location (mm)", "Notch depth (mm)", "Score"),
        ((1, 349.701, 1.1385, 0.000026), (2, 450.218, 1.0911, 0.406)),
    ),
    16: (
        "Waveform fits for the two shallow-notch candidates", "51",
        (
            "Branch", "Fitted location (mm)", "Fitted depth (mm)", "Final frequency score",
            "R error, 1 ms (%)", "R error, 80 ms (%)",
        ),
        (
            (1, 349.693, 1.13786, 0.000040, 0.375, 0.071),
            (2, 450.444, 1.14672, 0.5167, 2.065, 0.694),
        ),
    ),
    17: (
        "Maximum relative RMS error at R by estimation method", "52",
        ("Input noise (%)", "Frequency fit (%)", "Mechanical waveform fit (%)", "PINN waveform fit (%)"),
        (
            (0, 0.469228, 0.392820, 0.393091),
            (1, 0.558504, 0.384290, 0.384354),
            (5, 1.145350, 0.611858, 0.611869),
        ),
    ),
    18: (
        "Estimated dimensions for resolved notches at 5% noise", "52–53",
        (
            "Known location (mm)", "Known depth (mm)", "Estimated location (mm)",
            "Estimated depth (mm)", "Location error (mm)", "Depth error (mm)",
        ),
        (
            (150, 1.875, 149.543, 1.87930, -0.457, 0.00430),
            (350, 1.875, 349.681, 1.87993, -0.319, 0.00493),
            (550, 1.875, 549.841, 1.87971, -0.159, 0.00471),
            (550, 1.125, 549.805, 1.14056, -0.195, 0.01556),
        ),
    ),
    19: (
        "Maximum PINN error by pulse and reference condition", "53",
        ("Input noise (%)", "Clean R, 1 ms (%)", "Clean R, 80 ms (%)", "Noisy R, 1 ms (%)", "Noisy R, 80 ms (%)"),
        ((0, 0.393, 0.060, 0.393, 0.060), (1, 0.384, 0.075, 2.026, 0.548), (5, 0.612, 0.156, 9.949, 2.720)),
    ),
    20: (
        "Outcome for each tested notch geometry", "55",
        ("Centre from clamp (mm)", "1.125 mm depth", "1.875 mm depth"),
        ((150, "Ambiguous", "Unique"), (350, "Ambiguous", "Unique"), (550, "Unique", "Unique")),
    ),
}


REPORT_FIGURE_DIR = Path(__file__).resolve().with_name("report_figures")


SCREENS = {
    "Overview & Benchmark": "Cantilever notch identification · specimen, benchmarks, and validation.",
    "Beam & Notch Physics": "Reported specimen, local flexibility, and five-mode reference.",
    "Dual-Pulse Signals": "Inspect paired S1–S3 traces and the withheld R channel.",
    "Two-Stage PINN Solver": "Inspect recorded frequency decisions, refinement, and independent validation.",
    "ANSYS & Mesh Verification": "Review finite-element convergence, modal shifts, and solver checks.",
    "Run Audit Log": "Review, compare, and export diagnostics loaded in this session.",
}


def render_page_header(screen_name: str) -> None:
    status = "FINAL REPORT · DIAGNOSTIC STUDIO"
    st.html(
        f"""
        <header class="workspace-header">
            <div>
                <div class="breadcrumb">PINN-SHM <span aria-hidden="true">/</span> Workspace</div>
                <h1>{escape(screen_name)}</h1>
                <p>{escape(SCREENS[screen_name])}</p>
            </div>
            <div class="workspace-status workspace-status--report"><span aria-hidden="true"></span>{status}</div>
        </header>
        """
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


def report_frame(number: int) -> pd.DataFrame:
    _, _, columns, rows = REPORT_TABLES[number]
    return pd.DataFrame(rows, columns=columns)


def show_report_table(number: int, *, heading: bool = True, key_prefix: str = "") -> None:
    title, pages, _, _ = REPORT_TABLES[number]
    if heading:
        st.markdown(f"## {title}")
    frame = report_frame(number)
    render_dataframe(frame, report_precision=True)
    st.caption(f"Final report · Table {number} · PDF {pages}")
    st.download_button(
        f"Download Table {number} (CSV)",
        data=frame.to_csv(index=False),
        file_name=f"beam_report_table_{number:02}.csv",
        mime="text/csv",
        key=f"{key_prefix}download_report_table_{number}",
    )


def select_report_table(numbers: tuple[int, ...], *, key: str) -> None:
    number = st.selectbox(
        "Report table",
        numbers,
        format_func=lambda number: f"{number}. {REPORT_TABLES[number][0]}",
        key=key,
    )
    show_report_table(number, heading=False, key_prefix=f"{key}_")


def show_report_figure(number: int, caption: str) -> None:
    path = REPORT_FIGURE_DIR / f"figure-{number:02}.png"
    if path.is_file():
        st.image(str(path), caption=f"Final report · Figure {number}. {caption}", width="stretch")


def report_chart(frame: pd.DataFrame, x: str, series: tuple[tuple[str, str, str], ...],
                 y_label: str, *, bars: bool = False, categorical: bool = True) -> None:
    fig = go.Figure()
    for column, label, color in series:
        if bars:
            fig.add_bar(x=frame[x], y=frame[column], name=label, marker_color=color)
        else:
            fig.add_scatter(
                x=frame[x], y=frame[column], name=label, mode="lines+markers",
                line=dict(color=color, width=2), marker=dict(size=7),
            )
    fig.update_xaxes(title_text=x, type="category" if categorical else "linear")
    fig.update_yaxes(title_text=y_label)
    if bars:
        fig.update_layout(barmode="group")
    st.plotly_chart(
        clean_plot_layout(fig, height=290), width="stretch", theme=None,
        config={"displayModeBar": False},
    )


BENCHMARK_CASES = {
    "intact": (None, 0.0, "Intact"),
    "150-1.125": (150, 1.125, "Ambiguous"),
    "150-1.875": (150, 1.875, "Unique"),
    "350-1.125": (350, 1.125, "Ambiguous"),
    "350-1.875": (350, 1.875, "Unique"),
    "550-1.125": (550, 1.125, "Unique"),
    "550-1.875": (550, 1.875, "Unique"),
}
REPORT_BEAM = BeamParameters(damping_ratio=0.0)
BEAM_SPAN_MM = REPORT_BEAM.length * 1000
BEAM_THICKNESS_MM = REPORT_BEAM.height * 1000
NOTCH_LENGTH_MM = 1.0
SENSOR_CHANNELS = ("S1", "S2", "S3", "R")
SENSOR_LAYOUT = ((80, 4912, 2.177), (400, 28076, 1.706), (640, 42596, 2.684), (720, 47436, 2.177))
NOISE_LEVELS = (0, 1, 5)
PULSES = (1, 80)
ESTIMATION_METHODS = ("Frequency Fit Only", "Mechanical Waveform Fit", "PINN Waveform Fit")
SIGNAL_FIELDS = ("case_id", "pulse_ms", "noise_pct", "time_ms", *SENSOR_CHANNELS)
AUDIT_FIELDS = (
    "run_id", "timestamp", "case_id", "noise_pct", "seed", "method", "classification",
    "est_x_mm", "est_d_mm", "score_J", "err_R_1ms_pct", "err_R_80ms_pct", "retained_stage",
    "source",
)
REPORT_BENCHMARK = {
    (case_id, 5): (row[2], row[3], row[4], row[5])
    for case_id, row in zip(
        ("150-1.875", "350-1.875", "550-1.875", "550-1.125"),
        REPORT_TABLES[18][3],
        strict=True,
    )
}
REPORT_BENCHMARK[("350-1.875", 1)] = (349.683, 1.87991, -0.317, 0.00491)
REPORT_CANDIDATES = {
    ("350-1.125", 1): (
        ("Branch 1", 349.701, 1.1385, 0.000026),
        ("Branch 2", 450.218, 1.0911, 0.406),
    ),
    ("350-1.875", 1): (
        ("Accepted", 349.693, 1.88019, 0.0000251),
        ("Alternative", 450.232, 1.81608, 3.148),
    ),
    ("550-1.125", 0): (("Competing minimum", None, None, 1.0070),),
    ("550-1.125", 1): (("Competing minimum", None, None, 1.0096),),
    ("550-1.125", 5): (("Competing minimum", None, None, 1.0201),),
    ("intact", 5): (("Intact baseline", None, 0.0, 0.000592),),
}
REPORT_R_ERRORS = {
    ("350-1.875", 1): (0.362, 0.075, None, None),
    ("intact", 5): (0.612, None, None, None),
    ("150-1.875", 5): (None, None, 9.949, None),
}


def case_label(case_id: str) -> str:
    x, depth, _ = BENCHMARK_CASES[case_id]
    return "Intact beam" if x is None else f"{x} mm × {depth:.3f} mm"


def case_picker(key: str, default: str = "350-1.875") -> str:
    return st.selectbox(
        "Benchmark case", tuple(BENCHMARK_CASES),
        index=tuple(BENCHMARK_CASES).index(default), format_func=case_label, key=key,
    )


def evidence_badge(label: str) -> str:
    status = {
        "Unique": "green", "Pass": "green", "Accepted": "green",
        "Ambiguous": "amber", "Intact": "blue", "Rejected": "red", "Fail": "red",
    }[label]
    return f'<span class="evidence-badge evidence-badge--{status}">{label}</span>'


def show_benchmark_matrix(noise: int, statuses: list[str]) -> None:
    columns = (
        "Case", "Outcome", "Estimated x (mm)", "Estimated d (mm)", "Δx (mm)", "Δd (mm)",
        "Clean R · 1 ms (%)", "Clean R · 80 ms (%)", "Noisy R · 1 ms (%)", "Noisy R · 80 ms (%)",
    )
    rows = []
    for case_id, (_, _, status) in BENCHMARK_CASES.items():
        if status not in statuses:
            continue
        estimate = REPORT_BENCHMARK.get((case_id, noise), (None, 0.0 if status == "Intact" else None, None, None))
        errors = REPORT_R_ERRORS.get((case_id, noise), (None,) * 4)
        cells = [escape(case_label(case_id)), evidence_badge(status)]
        cells.extend("—" if value is None else f"{value:.6f}".rstrip("0").rstrip(".") for value in (*estimate, *errors))
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    if not rows:
        st.info("Select an outcome to see its benchmark cases.")
        return
    headers = "".join(f'<th scope="col">{escape(column)}</th>' for column in columns)
    st.html(
        '<div class="evidence-table" role="region" aria-label="Benchmark cases" tabindex="0">'
        f'<table><thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )
    st.caption("Final report · Tables 18–20 and §6.5. A dash means the report gives no value for that case and noise level.")


def show_engineering_figure(fig: go.Figure, key: str) -> None:
    st.plotly_chart(
        fig, key=key, width="stretch", theme=None,
        config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": key}},
    )


def plot_report_schematic(x: float | None, depth: float) -> go.Figure:
    fig = go.Figure()
    span = BEAM_SPAN_MM
    fig.add_shape(
        type="rect", x0=0, x1=span, y0=0, y1=3.1,
        line=dict(color=PLOT_PRIMARY, width=1.5), fillcolor="rgba(94, 106, 210, 0.18)",
    )
    fig.add_shape(type="line", x0=0, x1=0, y0=-0.7, y1=3.75, line=dict(color="#a1a1aa", width=2))
    for y in np.arange(-0.35, 3.8, 0.55):
        fig.add_shape(type="line", x0=-18, x1=0, y0=y-0.28, y1=y, line=dict(color="#a1a1aa", width=1))
    fig.add_annotation(x=0, y=-1.15, text="FIXED", showarrow=False, xanchor="left",
                       font=dict(family=PLOT_DATA_FONT, size=10, color="#a1a1aa"))
    fig.add_annotation(
        x=span, y=5.3, ax=span, ay=3.1, xref="x", yref="y", axref="x", ayref="y",
        text="", showarrow=True, arrowhead=2, arrowcolor="#a1a1aa",
    )
    fig.add_annotation(x=span, y=5.65, text="Tip force", showarrow=False, xanchor="right",
                       font=dict(size=10, color="#a1a1aa"))
    for i, (channel, (distance, _, _)) in enumerate(zip(SENSOR_CHANNELS, SENSOR_LAYOUT, strict=True)):
        fit = channel != "R"
        y = 4.25 if i % 2 == 0 else 6.45
        fig.add_shape(type="line", x0=distance, x1=distance, y0=3.1, y1=y,
                      line=dict(color="#71717a", width=1, dash="dot"))
        fig.add_scatter(
            x=[distance], y=[y], mode="markers+text", text=[f"{channel} {distance}"],
            textposition="top center", textfont=dict(family=PLOT_DATA_FONT, size=10, color="#d4d4d8"),
            cliponaxis=False, showlegend=False,
            marker=dict(color=PLOT_HEALTHY if fit else PLOT_DAMAGE, symbol="triangle-down" if fit else "diamond", size=10),
            hovertemplate=f"{'Fitting' if fit else 'Withheld validation'}: {channel} · {distance} mm<extra></extra>",
        )
    if x is not None and depth > 0:
        fig.add_shape(type="line", x0=x, x1=x, y0=-0.7, y1=3.1,
                      line=dict(color=PLOT_DAMAGE, width=1.5, dash="dot"))
        fig.add_scatter(
            x=[x], y=[-0.85], mode="markers+text", text=[f"Notch at {x:g} mm"],
            textposition="bottom center", textfont=dict(family=PLOT_DATA_FONT, size=10, color="#fbbf24"),
            cliponaxis=False, showlegend=False, marker=dict(color=PLOT_DAMAGE, symbol="diamond", size=7),
            hovertemplate=f"Notch centre: {x:g} mm<br>Depth: {depth:g} mm<extra></extra>",
        )
    fig.update_xaxes(title_text="Distance from clamp (mm)", range=[-40, span + 45], tickvals=[0, 200, 400, 600, span])
    fig.update_yaxes(visible=False, range=[-2.6, 8.25])
    return clean_plot_layout(fig, height=230)


def show_schematic(x: float | None, depth: float, *, key: str) -> None:
    show_engineering_figure(plot_report_schematic(x, depth), key)
    st.caption("Longitudinal positions are in millimetres. Thickness is exaggerated in this view. Amber identifies R and the notch centre.")


def plot_notch_detail(depth: float) -> go.Figure:
    thickness = BEAM_THICKNESS_MM
    floor = thickness - depth
    half_cut = NOTCH_LENGTH_MM / 2
    width = REPORT_BEAM.width * 1000
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Side elevation", "Notch section"), horizontal_spacing=0.17)

    fig.add_scatter(
        x=[-4, 4, 4, half_cut, half_cut, -half_cut, -half_cut, -4, -4],
        y=[0, 0, thickness, thickness, floor, floor, thickness, thickness, 0],
        mode="lines", fill="toself", fillcolor="rgba(94, 106, 210, 0.22)",
        line=dict(color=PLOT_PRIMARY, width=2), hoverinfo="skip", showlegend=False, row=1, col=1,
    )
    fig.add_shape(type="rect", x0=0, x1=width, y0=0, y1=floor,
                  line=dict(color=PLOT_PRIMARY, width=2), fillcolor="rgba(94, 106, 210, 0.22)", row=1, col=2)
    if depth > 0:
        for column, start, end in ((1, -half_cut, half_cut), (2, 0, width)):
            fig.add_shape(type="rect", x0=start, x1=end, y0=floor, y1=thickness,
                          line=dict(color=PLOT_DAMAGE, width=1, dash="dot"),
                          fillcolor="rgba(245, 158, 11, 0.12)", row=1, col=column)
        fig.add_annotation(
            x=0, y=thickness + 0.35, text=f"{NOTCH_LENGTH_MM:g} mm cut", showarrow=False,
            font=dict(family=PLOT_DATA_FONT, size=10, color="#fbbf24"), row=1, col=1,
        )
        fig.add_annotation(
            x=width / 2, y=(thickness + floor) / 2, text=f"d = {depth:g} mm", showarrow=False,
            font=dict(family=PLOT_DATA_FONT, size=10, color="#fbbf24"), row=1, col=2,
        )
    else:
        fig.add_annotation(x=0, y=thickness + 0.35, text="Intact surface", showarrow=False, row=1, col=1)
    fig.add_annotation(
        x=width / 2, y=floor / 2, text=f"{floor:.3f} mm remaining", showarrow=False,
        font=dict(family=PLOT_DATA_FONT, size=10, color="#fafafa"), row=1, col=2,
    )
    fig.update_xaxes(title_text="Offset (mm)", range=[-4.5, 4.5], tickvals=[-4, 0, 4], row=1, col=1)
    fig.update_xaxes(title_text="Width (mm)", range=[-2, width + 2], tickvals=[0, width], row=1, col=2)
    fig.update_yaxes(range=[-0.6, 6.45], tickvals=[0, thickness], title_text="Height (mm)", row=1, col=1)
    fig.update_yaxes(range=[-0.6, 6.45], tickvals=[0, thickness], row=1, col=2)
    fig = clean_plot_layout(fig, height=240)
    fig.update_layout(margin_t=35)
    return fig


def show_pulse_profiles() -> None:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("1 ms pulse", "80 ms pulse"), shared_yaxes=True)
    for col, (pulse, color) in enumerate(zip(PULSES, (PLOT_PRIMARY, PLOT_HEALTHY), strict=True), 1):
        fig.add_scatter(
            x=[0, pulse / 2, pulse], y=[0, 1, 0], mode="lines+markers", fill="tozeroy",
            line=dict(color=color, width=2), showlegend=False,
            hovertemplate="%{x:g} ms · %{y:g} N<extra></extra>", row=1, col=col,
        )
        fig.update_xaxes(title_text="Time (ms)", tickvals=[0, pulse / 2, pulse], row=1, col=col)
        fig.add_annotation(
            x=pulse / 2, y=0.38, text=f"{pulse / 2000:g} N·s", showarrow=False,
            font=dict(family=PLOT_DATA_FONT, size=10, color="#fafafa"), row=1, col=col,
        )
    fig.update_yaxes(range=[0, 1.12], tickvals=[0, 0.5, 1])
    fig.update_yaxes(title_text="Tip force (N)", row=1, col=1)
    fig = clean_plot_layout(fig, height=240)
    fig.update_layout(margin_t=34)
    show_engineering_figure(fig, "dual-tip-force-pulses")
    st.caption("Report §3.9. Both profiles peak at 1 N. Each panel uses its own time scale.")


def show_recorded_sample() -> None:
    records = report_frame(9)
    fig = go.Figure()
    for color, row in zip((PLOT_PRIMARY, PLOT_HEALTHY), records.itertuples(index=False, name=None), strict=True):
        pulse, solver_time, *acceleration = row
        fig.add_bar(
            x=SENSOR_CHANNELS, y=acceleration, name=f"{pulse:g} ms pulse", marker_color=color,
            text=[f"{value:+.3f}" for value in acceleration], textposition="outside",
            textfont=dict(family=PLOT_DATA_FONT, size=10), cliponaxis=False,
            hovertemplate=f"%{{x}} · %{{y:+.3f}} m/s²<br>Solver time {solver_time:g} ms<extra></extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Acceleration (m/s²)", range=[-6.4, 6.4])
    show_engineering_figure(clean_plot_layout(fig, height=315), "first-retained-acceleration")
    st.caption("Table 9. Clean ANSYS values at 0.4 ms after unloading for the 350 mm × 1.875 mm notch. R is the withheld channel.")


def show_modal_gain() -> None:
    data = report_frame(8)
    ratios = data["Amplitude ratio (80 ms / 1 ms)"]
    fig = go.Figure()
    for mode, frequency, ratio in zip(data["Bending mode"], data["Frequency (Hz)"], ratios, strict=True):
        color = PLOT_HEALTHY if ratio >= 1 else PLOT_PRIMARY
        fig.add_scatter(x=[mode, mode], y=[1, ratio], mode="lines",
                        line=dict(color=color, width=2), hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=[mode], y=[ratio], mode="markers+text",
                        text=[f"{ratio:g}×"], textposition="middle right",
                        textfont=dict(family=PLOT_DATA_FONT, size=10, color="#d4d4d8"),
                        marker=dict(color=color, size=9), cliponaxis=False, showlegend=False,
                        hovertemplate=f"Mode {mode} · {frequency:g} Hz<br>Gain {ratio:g}×<extra></extra>")
    fig.add_hline(y=1, line_color=PLOT_REFERENCE, line_dash="dot")
    fig.update_xaxes(title_text="Bending mode", tickvals=list(data["Bending mode"]), range=[0.65, 5.65])
    fig.update_yaxes(title_text="80 ms / 1 ms amplitude", type="log")
    show_engineering_figure(clean_plot_layout(fig, height=260), "modal-amplitude-gain")
    st.caption("Table 8. Points above 1× identify modes amplified by the 80 ms pulse.")


def show_validation_errors(clean: tuple, noisy: tuple) -> None:
    fig = go.Figure()
    for name, pair, color, symbol in (
        ("Clean reference", clean, PLOT_HEALTHY, "circle"),
        ("Noisy reference", noisy, PLOT_DAMAGE, "diamond"),
    ):
        points = [(f"{pulse} ms", error) for pulse, error in zip(PULSES, pair, strict=True) if error is not None]
        if points:
            labels, values = zip(*points, strict=True)
            fig.add_scatter(
                x=labels, y=values, name=name, mode="markers+text",
                text=[f"{error:.3f}%" for error in values], textposition="top center",
                textfont=dict(family=PLOT_DATA_FONT, size=10, color="#d4d4d8"),
                marker=dict(color=color, size=11, symbol=symbol), cliponaxis=False,
                hovertemplate="%{x} · %{y:.3f}%<extra>%{fullData.name}</extra>",
            )
    fig.add_hline(y=5, line_color=PLOT_REFERENCE, line_dash="dash")
    fig.update_xaxes(title_text="Pulse duration", type="category", categoryorder="array", categoryarray=["1 ms", "80 ms"])
    fig.update_yaxes(
        title_text="Relative RMS error (%)", type="log", range=[-1.45, 1.4],
        tickvals=[0.05, 0.1, 0.3, 1, 5, 10],
    )
    show_engineering_figure(clean_plot_layout(fig, height=260), "validation-rms-by-pulse")
    st.caption("Dashed line: 5% target for the clean reference.")


def show_mesh_refinement() -> None:
    data = report_frame(6)
    depths = [f"{depth:.3f} mm" for depth in data["Depth (mm)"]]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Solid elements", "Nodes"))
    for column, measure in enumerate(("elements", "nodes"), 1):
        for name, color in (("Coarse", PLOT_PRIMARY), ("Fine", PLOT_HEALTHY)):
            counts = data[f"{name} {measure}"]
            fig.add_bar(
                x=depths, y=counts, name=name, legendgroup=name, showlegend=column == 1,
                marker_color=color, text=[f"{count:,}" for count in counts], textposition="outside",
                textfont=dict(family=PLOT_DATA_FONT, size=9),
                hovertemplate="%{x} notch · %{y:,d}<extra>%{fullData.name}</extra>",
                row=1, col=column,
            )
        fig.update_yaxes(range=[0, data[f"Fine {measure}"].max() * 1.18], tickformat="~s", row=1, col=column)
        fig.update_xaxes(title_text="Depth", row=1, col=column)
    fig.update_layout(barmode="group")
    fig = clean_plot_layout(fig, height=290)
    fig.update_layout(margin_t=37)
    show_engineering_figure(fig, "mesh-element-and-node-counts")
    st.caption("Table 6. Element and node counts are totals for each mesh of the 350 mm notch cases.")


def show_mode_selection() -> None:
    data = report_frame(7)
    fig = go.Figure()
    for retained, level, color, style in (
        (True, "Retained", PLOT_HEALTHY, "circle"),
        (False, "Excluded", PLOT_DAMAGE, "x"),
    ):
        chosen = data.loc[data["Bending mode retained"].ne("—").eq(retained)]
        fig.add_scatter(
            x=chosen["Frequency (Hz)"], y=[level] * len(chosen), mode="markers",
            name=level, showlegend=False, marker=dict(color=color, size=10, symbol=style),
            customdata=chosen[["ANSYS mode", "Vertical fraction (%)"]],
            hovertemplate="Native mode %{customdata[0]} · %{x:.4f} Hz<br>Vertical fraction %{customdata[1]}%<extra></extra>",
        )
    fig.update_xaxes(title_text="Native ANSYS frequency (Hz)", range=[-10, 390])
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=["Excluded", "Retained"], range=[-0.55, 1.55])
    show_engineering_figure(clean_plot_layout(fig, height=200), "vertical-mode-selection")
    st.caption("Table 7. The >90% vertical-motion criterion retained native modes 1, 3, 4, 6, and 7 for the 350 mm × 1.875 mm notch.")


def compliance_coordinate(depth):
    return (NOTCH_LENGTH_MM / BEAM_SPAN_MM) * ((1 - np.asarray(depth) / BEAM_THICKNESS_MM) ** -3 - 1)


def interpolate_flexibility(coordinate: np.ndarray) -> np.ndarray:
    anchor_depths, anchor_flexibility = np.asarray(REPORT_TABLES[12][3]).T
    knots = compliance_coordinate(anchor_depths)
    try:
        from scipy.interpolate import PchipInterpolator
    except ImportError:
        # The four report anchors have strictly positive secant slopes.
        h = np.diff(knots)
        slope = np.diff(anchor_flexibility) / h
        weights_left = 2 * h[1:] + h[:-1]
        weights_right = h[1:] + 2 * h[:-1]
        interior = (weights_left + weights_right) / (weights_left / slope[:-1] + weights_right / slope[1:])
        first = max(0.0, ((2 * h[0] + h[1]) * slope[0] - h[0] * slope[1]) / (h[0] + h[1]))
        last = max(0.0, ((2 * h[-1] + h[-2]) * slope[-1] - h[-1] * slope[-2]) / (h[-1] + h[-2]))
        tangent = np.r_[first, interior, last]
        segment = np.clip(np.searchsorted(knots, coordinate, side="right") - 1, 0, len(h) - 1)
        t = (coordinate - knots[segment]) / h[segment]
        result = (
            (2 * t**3 - 3 * t**2 + 1) * anchor_flexibility[segment]
            + (t**3 - 2 * t**2 + t) * h[segment] * tangent[segment]
            + (3 * t**2 - 2 * t**3) * anchor_flexibility[segment + 1]
            + (t**3 - t**2) * h[segment] * tangent[segment + 1]
        )
        return np.where((coordinate >= knots[0]) & (coordinate <= knots[-1]), result, np.nan)
    return PchipInterpolator(knots, anchor_flexibility, extrapolate=False)(coordinate)


def show_calibration(depth: float) -> None:
    anchor_depths, flexibility = np.asarray(REPORT_TABLES[12][3]).T
    depths = np.linspace(0, 2.25, 120)
    coordinates = compliance_coordinate(depths)
    operating_coordinate = float(compliance_coordinate(depth))
    operating_eta = float(interpolate_flexibility(np.asarray(operating_coordinate)))
    fig = go.Figure()
    fig.add_scatter(x=coordinates, y=interpolate_flexibility(coordinates), mode="lines", name="PCHIP",
                    line=dict(color=PLOT_PRIMARY, width=2), customdata=depths,
                    hovertemplate="d = %{customdata:.3f} mm<br>g(d) = %{x:.6f}<br>η = %{y:.6f}<extra></extra>")
    fig.add_scatter(x=compliance_coordinate(anchor_depths), y=flexibility, mode="markers", name="Report anchors",
                    marker=dict(color=PLOT_HEALTHY, size=8))
    fig.add_scatter(x=[operating_coordinate], y=[operating_eta], mode="markers", name="Active notch",
                    marker=dict(color=PLOT_DAMAGE, size=11, symbol="diamond"))
    fig.update_xaxes(title_text="Compliance coordinate g(d)", tickformat=".5f")
    fig.update_yaxes(title_text="Rotational flexibility η", tickformat=".4f")
    st.plotly_chart(clean_plot_layout(fig, height=285), width="stretch", theme=None, config={"displayModeBar": False})
    volume_mm3 = NOTCH_LENGTH_MM * (REPORT_BEAM.width * 1000) * depth
    mass_g = volume_mm3 * REPORT_BEAM.density * 1e-6
    inertia_ratio = (1 - depth / BEAM_THICKNESS_MM) ** 3
    render_dataframe(pd.DataFrame(
        [(volume_mm3, mass_g, inertia_ratio, operating_coordinate, operating_eta)],
        columns=["Volume removed (mm³)", "Steel removed (g)", "I₍d₎ / I₀", "g(d)", "η"],
    ).round(8), report_precision=True)
    st.caption("Table 12 calibration interpolated over 0–2.25 mm. The curve describes local flexibility.")


def parse_signal_upload(uploaded_file) -> pd.DataFrame:
    content = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".json"):
        rows = json.loads(content.decode("utf-8-sig"))
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("A signal JSON file must contain a nonempty list of row objects.")
        frame = pd.DataFrame(rows)
    elif uploaded_file.name.lower().endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(content))
    else:
        raise ValueError("Choose CSV or JSON.")
    required = set(SIGNAL_FIELDS) - {"R"}
    missing = required - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Missing signal rows or columns: {', '.join(sorted(missing)) or 'no rows'}.")
    frame = frame.reindex(columns=SIGNAL_FIELDS).copy()
    frame["case_id"] = frame["case_id"].astype("string").str.strip()
    if frame["case_id"].isna().any() or frame["case_id"].eq("").any():
        raise ValueError("Every row needs a case ID.")
    for column in SIGNAL_FIELDS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[list(SIGNAL_FIELDS[1:-1])].to_numpy(dtype=float)).all():
        raise ValueError("Pulse, noise, time, and fitting channels require finite numeric values.")
    if not np.isfinite(frame["R"].dropna().to_numpy(dtype=float)).all():
        raise ValueError("Validation values must be finite wherever R is provided.")
    if not frame["pulse_ms"].isin(PULSES).all() or not frame["noise_pct"].isin(NOISE_LEVELS).all():
        raise ValueError("Use pulses of 1 and 80 ms and noise levels of 0%, 1%, or 5%.")
    if not frame["time_ms"].between(0.4, 500.0).all():
        raise ValueError("Use elapsed time from 0.4 to 500 ms after unloading.")
    frame = frame.sort_values(["case_id", "noise_pct", "pulse_ms", "time_ms"]).reset_index(drop=True)
    for (case, noise), pair in frame.groupby(["case_id", "noise_pct"]):
        short, long = (pair.loc[pair["pulse_ms"].eq(pulse), "time_ms"].to_numpy() for pulse in PULSES)
        if len(short) < 2 or len(short) != len(long) or not np.allclose(short, long, rtol=0, atol=1e-8):
            raise ValueError(f"{case} at {noise:g}% needs both pulses on the same sample grid.")
        if not np.allclose(np.diff(short), 0.2, rtol=0, atol=1e-7):
            raise ValueError(f"{case} at {noise:g}% must be sampled every 0.2 ms, with no duplicate times.")
        for _, pulse_rows in pair.groupby("pulse_ms"):
            present = pulse_rows["R"].notna()
            if present.any() and not present.all():
                raise ValueError(f"{case} at {noise:g}% requires a complete R channel per pulse when supplied.")
    return frame


def show_signal_pair(pair: pd.DataFrame, upper: float) -> None:
    signals = pair.loc[pair["time_ms"].le(upper)]
    fitting = make_subplots(rows=3, cols=2, shared_xaxes=True, shared_yaxes="rows",
                            column_titles=("1 ms pulse", "80 ms pulse"), vertical_spacing=0.07)
    for column, pulse in enumerate(PULSES, 1):
        record = signals.loc[signals["pulse_ms"].eq(pulse)]
        for row, channel in enumerate(SENSOR_CHANNELS[:3], 1):
            fitting.add_scatter(x=record["time_ms"], y=record[channel], mode="lines",
                                line=dict(color=PLOT_PRIMARY if column == 1 else PLOT_HEALTHY, width=1.6),
                                name=channel, showlegend=False, row=row, col=column)
            fitting.update_yaxes(title_text=channel, row=row, col=1)
        fitting.update_xaxes(title_text="Time after unloading (ms)", row=3, col=column)
    fitting = clean_plot_layout(fitting, height=610)
    fitting.update_layout(margin_t=36)
    st.plotly_chart(fitting, width="stretch", theme=None, config={"displayModeBar": False})
    validation = signals.dropna(subset=["R"])
    if not validation.empty:
        st.markdown("## Withheld channel R")
        validation = validation.pivot(index="time_ms", columns="pulse_ms", values="R")
        labels = ((1, "1 ms pulse", PLOT_PRIMARY), (80, "80 ms pulse", PLOT_DAMAGE))
        series = tuple(entry for entry in labels if entry[0] in validation)
        report_chart(
            validation.reset_index().rename(columns={"time_ms": "Time after unloading (ms)"}),
            "Time after unloading (ms)", series, "Acceleration (m/s²)", categorical=False,
        )


def export_payload(frame: pd.DataFrame, stem: str, label: str, *, key: str) -> None:
    with st.container(horizontal=True):
        st.download_button(f"Download {label} (CSV)", frame.to_csv(index=False),
                           f"{stem}.csv", "text/csv", key=f"{key}_csv")
        st.download_button(f"Download {label} (JSON)", frame.to_json(orient="records", double_precision=15),
                           f"{stem}.json", "application/json", key=f"{key}_json")


def show_method_comparison() -> None:
    report_chart(
        report_frame(17), "Input noise (%)",
        (("Frequency fit (%)", "Frequency fit", PLOT_DAMAGE),
         ("Mechanical waveform fit (%)", "Mechanical fit", PLOT_HEALTHY),
         ("PINN waveform fit (%)", "PINN fit", PLOT_PRIMARY)),
        "Relative RMS error at R (%)", bars=True,
    )
    st.caption("Table 17 · Same five resolved or intact geometries and both pulses at each noise level.")


def screen_overview() -> None:
    cards = (
        render_metric_card("Benchmark trials", "21 PINN / 77 Freq", "7 geometries · noise at 0%, 1%, and 5%"),
        render_metric_card("Unique resolution", "12 / 18", "Notched PINN trials · 3/3 intact classified"),
        render_metric_card("Max geometry error", "0.457 / 0.0156 mm", "Location / depth among resolved PINN trials"),
        render_metric_card("Max clean R error", "0.612%", "5% target across 15 resolved or intact trials"),
    )
    st.html(f'<div class="metric-grid">{"".join(cards)}</div>')
    left, right = st.columns(2)
    with left, st.container(key="panel-studio-overview-beam"):
        st.markdown("## Beam and sensor topology")
        case = case_picker("overview_beam_case")
        x, depth, _ = BENCHMARK_CASES[case]
        show_schematic(x, depth, key="overview_schematic")
    with right, st.container(key="panel-studio-overview-methods"):
        st.markdown("## Validation error by method")
        show_method_comparison()
    with st.container(key="panel-studio-overview-benchmark"):
        st.markdown("## Benchmark matrix")
        noise = st.select_slider("Input noise (%)", NOISE_LEVELS, value=5, key="benchmark_noise")
        filters = st.multiselect("Outcomes", ("Unique", "Ambiguous", "Intact"),
                                 default=("Unique", "Ambiguous", "Intact"))
        show_benchmark_matrix(noise, filters)
        with st.expander("Report classification and geometry tables"):
            show_report_table(13)
            show_report_table(20)
            show_report_table(18)
        with st.expander("Browse all report tables"):
            select_report_table(tuple(REPORT_TABLES), key="report_index")


def screen_physics() -> None:
    left, right = st.columns([0.8, 1.2])
    with left, st.container(key="panel-studio-physics-controls"):
        st.markdown("## Notch parameter explorer")
        x = st.slider("Centre from clamp x (mm)", 50.0, 750.0, 350.0, step=0.5)
        depth = st.slider("Depth d (mm)", 0.0, 2.25, 1.875, step=0.005, format="%.3f")
        if depth == 2.25:
            st.warning("The notch is at the calibrated depth limit of 2.25 mm.")
        st.caption("The rectangular cut is 1 mm along the beam and spans its 25 mm width.")
        show_report_table(3)
        st.markdown("## Sensor topology")
        render_dataframe(pd.DataFrame(
            [(channel, mm, mm/800, node, 2, "Fitting" if channel != "R" else "Withheld validation")
             for channel, (mm, node, _) in zip(SENSOR_CHANNELS, SENSOR_LAYOUT, strict=True)],
            columns=["Channel", "From clamp (mm)", "x/L", "ANSYS node", "Mass (g)", "Role"],
        ), report_precision=True)
        st.caption("Final report · Table 5 and §4.7.")
    with right, st.container(key="panel-studio-physics-plots"):
        st.markdown("## Active notch geometry")
        show_schematic(x, depth, key="explorer_schematic")
        st.markdown("## Local notch section")
        show_engineering_figure(plot_notch_detail(depth), "active-notch-section")
        st.caption(f"The side view is centred at {x:g} mm from the clamp. The views use different horizontal scales.")
        st.markdown("## Depth–flexibility calibration")
        show_calibration(depth)
    with st.container(key="panel-studio-physics-modes"):
        st.markdown("## Five-mode reference")
        modes = report_frame(4)
        modes["Native notched mode"] = [1, 3, 4, 6, 7]
        modes["Notched Z fraction (%)"] = [99.995, 99.959, 99.680, 99.968, 99.740]
        modes["Notched ANSYS (Hz)"] = report_frame(14)["Notched ANSYS (Hz)"]
        modes["Notched fit at 1% (Hz)"] = report_frame(14)["Fitted at 1% noise (Hz)"]
        render_dataframe(modes, report_precision=True)
        st.caption("Tables 4, 7, and 14 · Notched values are the recorded 350 mm × 1.875 mm case. The >90% Z filter selected modes 1, 3, 4, 6, and 7 from the eight native modes.")
        with st.expander("Report figures and modal tables"):
            show_report_figure(2, "Beam and sensor placement.")
            show_report_table(7)
            show_report_table(12)


def screen_signals() -> None:
    inspector, sampling, transfer = st.tabs(["Waveforms", "Sampling and noise", "Import / Export"])
    with inspector, st.container(key="panel-studio-signals-inspector"):
        uploaded = st.session_state.signal_records
        available_cases = tuple(BENCHMARK_CASES) + tuple(sorted(set(uploaded["case_id"]) - set(BENCHMARK_CASES)))
        left, middle, right = st.columns(3)
        case_id = left.selectbox(
            "Case", available_cases, index=available_cases.index("350-1.875"),
            format_func=lambda case: case_label(case) if case in BENCHMARK_CASES else case,
        )
        noise = middle.selectbox("Input noise (%)", NOISE_LEVELS, index=1)
        seed = right.selectbox("Noise preview seed", (7, 19, 31))
        window = st.radio("Elapsed window", ("First 40 ms", "Full record"), horizontal=True)
        case_records = uploaded.loc[uploaded["case_id"].eq(case_id)]
        pair = case_records.loc[case_records["noise_pct"].eq(noise)]
        if pair.empty and noise and not case_records.loc[case_records["noise_pct"].eq(0)].empty:
            if st.checkbox("Preview added Gaussian noise from the imported clean pair"):
                pair = case_records.loc[case_records["noise_pct"].eq(0)].copy()
                rng = np.random.default_rng(seed)
                for channel, (_, _, scale) in zip(SENSOR_CHANNELS, SENSOR_LAYOUT, strict=True):
                    pair[channel] = pair[channel].astype(float) + (noise / 100) * scale * rng.standard_normal(len(pair))
                st.caption("Preview only. The uploaded file and its recorded results are preserved.")
        if not pair.empty:
            show_signal_pair(pair, 40 if window == "First 40 ms" else 500)
        elif case_id == "350-1.875":
            st.markdown("## First recorded acceleration")
            show_recorded_sample()
            st.caption("This figure uses the tabulated clean sample. Import the paired time series to inspect the full waveforms.")
            with st.expander("Original waveform figure from the report"):
                show_report_figure(11, "Original 40 ms view of the S1–S3 fitting traces at 1% noise.")
        else:
            st.info("No matching numerical waveform pair is available. Import the record or select the 350 mm × 1.875 mm benchmark at 1% for the report figure.")
        st.caption("At the reported worked case, clean 80 ms RMS was 0.202 m/s² at S1 and 3.363 m/s² at S3.")
    with sampling, st.container(key="panel-studio-signals-sampling"):
        st.markdown("## Excitation and acquisition")
        show_pulse_profiles()
        render_dataframe(pd.DataFrame([(1, 1, 0.0005), (80, 1, 0.040)],
                                      columns=["Pulse (ms)", "Peak force (N)", "Impulse (N·s)"]),
                         report_precision=True)
        st.caption("Triangular tip pulses · 2,499 samples at 0.2 ms · 0.4–500 ms after unloading · every 64th solver step.")
        st.caption("Newmark parameters: δ = 3.125 µs, β = 0.25250625, γ = 0.505.")
        st.markdown("## Reference scales for Gaussian noise")
        render_dataframe(pd.DataFrame(
            [(channel, scale, 0.01 * scale, 0.05 * scale)
             for channel, (_, _, scale) in zip(SENSOR_CHANNELS, SENSOR_LAYOUT, strict=True)],
            columns=["Channel", "Qₛ (m/s²)", "1% σ (m/s²)", "5% σ (m/s²)"],
        ).round(6), report_precision=True)
        st.caption("The 1% setting corresponds to approximately 10.8% of the worked example’s local long-pulse RMS at S1.")
        with st.expander("Worked-case noise sensitivity"):
            channels = ("S1", "S3")
            clean_rms = ((2.140, 0.202), (2.704, 3.363))
            channel_rows = []
            for channel, (short, long) in zip(channels, clean_rms, strict=True):
                sigma = 0.01 * SENSOR_LAYOUT[SENSOR_CHANNELS.index(channel)][2]
                channel_rows.append((channel, short, long, sigma, 100 * sigma / short, 100 * sigma / long))
            render_dataframe(pd.DataFrame(
                channel_rows,
                columns=["Channel", "1 ms RMS (m/s²)", "80 ms RMS (m/s²)", "Noise σ (m/s²)",
                         "σ / 1 ms RMS (%)", "σ / 80 ms RMS (%)"],
            ).round(5), report_precision=True)
            st.caption("Section 6.3 gives the full-record clean RMS for S1 and S3 at the 350 mm × 1.875 mm notch.")
        st.markdown("## Modal gain from pulse duration")
        show_modal_gain()
        show_report_table(8)
        show_report_table(9)
    with transfer, st.container(key="panel-studio-signals-transfer"):
        st.markdown("## Import paired acceleration records")
        st.caption("CSV or JSON rows: case_id, pulse_ms, noise_pct, time_ms, S1, S2, S3, and optional R. Use acceleration in m/s² and a shared 0.2 ms time grid for both pulses.")
        upload = st.file_uploader("Paired acceleration file", type=("csv", "json"), key="waveforms_upload")
        if st.button("Import paired records", type="primary", disabled=upload is None):
            try:
                incoming = parse_signal_upload(upload)
                current = st.session_state.signal_records
                identity = ["case_id", "noise_pct"]
                incoming_pairs = pd.MultiIndex.from_frame(incoming[identity])
                retained = current.loc[~pd.MultiIndex.from_frame(current[identity]).isin(incoming_pairs)]
                st.session_state.signal_records = pd.concat([retained, incoming], ignore_index=True) if not retained.empty else incoming
            except (ValueError, TypeError, UnicodeError) as exc:
                st.error(f"Import failed: {exc}")
            else:
                st.success(f"Imported {len(incoming):,} samples. Existing pairs with matching case and noise were replaced.")
        if not st.session_state.signal_records.empty:
            export_payload(st.session_state.signal_records, "dual_pulse_records", "paired records", key="signals_export")
        st.markdown("## Benchmark case records")
        benchmark = pd.DataFrame(
            [(case, case_label(case), "Healthy" if x is None else "Damaged", "Verified",
              depth, x / 800 if x is not None else None, x, status)
             for case, (x, depth, status) in BENCHMARK_CASES.items()],
            columns=["case_id", "specimen", "state", "status", "notch_depth_mm", "notch_loc_ratio",
                     "notch_x_mm", "classification"],
        )
        export_payload(benchmark, "report_benchmark_cases", "benchmark cases", key="benchmark_export")
        with st.expander("Import or export workspace case records"):
            case_file = st.file_uploader("Case record file", type=("csv", "json"), key="studio_cases_upload")
            st.caption("Workspace cases use case_id, specimen, state (Healthy or Damaged), and status (Verified or Processed).")
            if st.button("Import workspace cases", disabled=case_file is None):
                try:
                    imported = parse_records_upload(case_file)
                except (ValueError, TypeError, UnicodeError) as exc:
                    st.error(f"Import failed: {exc}")
                else:
                    st.session_state.database_records.extend(imported)
                    st.success(f"Imported {len(imported)} workspace cases.")
            if st.session_state.database_records:
                workspace = pd.DataFrame(st.session_state.database_records)
                render_dataframe(workspace)
                export_payload(workspace, "workspace_cases", "workspace cases", key="workspace_export")


def make_report_replay(case: str, noise: int, seed: int, method: str) -> dict:
    key = (case, noise)
    x, _, status = BENCHMARK_CASES[case]
    estimate = REPORT_BENCHMARK.get(key, (None,) * 4) if seed == 7 and method == ESTIMATION_METHODS[2] else (None,) * 4
    score = None
    if seed == 7 and case in {"350-1.875", "intact"} and key in REPORT_CANDIDATES:
        score = REPORT_CANDIDATES[key][0][3]
        if method == ESTIMATION_METHODS[0] and case == "350-1.875":
            estimate = (349.693, 1.88019, None, None)
    errors = REPORT_R_ERRORS.get(key, (None,) * 4) if seed == 7 and method == ESTIMATION_METHODS[2] else (None,) * 4
    recorded_status = status if seed == 7 or (noise == 1 and case in {"350-1.125", "350-1.875"}) else None
    now = datetime.now()
    return dict(zip(AUDIT_FIELDS, (
        f"REPLAY-{now:%Y%m%d-%H%M%S-%f}", now.isoformat(timespec="seconds"), case, noise, seed, method,
        recorded_status, estimate[0], 0.0 if x is None and recorded_status else estimate[1],
        score, errors[0], errors[1], None, "Final report replay",
    ), strict=True))


def show_stage_one(case: str, noise: int) -> None:
    st.markdown("## Stage 1 · Frequency selection")
    candidates = REPORT_CANDIDATES.get((case, noise), ())
    if not candidates:
        st.caption("The report gives the classification for the primary trials. Candidate scores for this selection were not tabulated.")
        return
    points = [row for row in candidates if row[1] is not None]
    if points:
        fig = go.Figure()
        for label, location, depth, score in points:
            fig.add_scatter(
                x=[location], y=[score], mode="markers", name=label,
                marker=dict(size=11, color=PLOT_HEALTHY if score <= 1 else "#f87171"),
                hovertemplate=f"x = {location:g} mm<br>d = {depth:g} mm<br>J = {score:g}<extra></extra>",
            )
        fig.add_hline(y=1, line_dash="dash", line_color=PLOT_REFERENCE, annotation_text="Acceptance threshold J = 1")
        fig.update_xaxes(title_text="Centre from clamp (mm)", range=[100, 700])
        fig.update_yaxes(title_text="Frequency score J", type="log", exponentformat="power")
        show_engineering_figure(clean_plot_layout(fig, height=265), "frequency-candidate-scores")
    rows = "".join(
        f'<tr><td>{label}</td><td>{location if location is not None else "—"}</td>'
        f'<td>{depth if depth is not None else "—"}</td><td>{f"{score:.7f}".rstrip("0").rstrip(".")}</td>'
        f'<td>{evidence_badge("Accepted" if score <= 1 else "Rejected")}</td></tr>'
        for label, location, depth, score in candidates
    )
    st.html(
        '<div class="evidence-table" role="region" aria-label="Recorded frequency candidates" tabindex="0">'
        '<table><thead><tr><th>Candidate</th><th>x (mm)</th><th>d (mm)</th><th>J</th><th>Decision</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
    )
    if (case, noise) == ("350-1.125", 1):
        st.warning("Both minima were accepted. The roughly 101 mm separation leaves the notch location ambiguous.")
    if case.startswith("350-") and noise == 1:
        with st.expander("Original frequency-score landscape"):
            show_report_figure(13, "Depth-minimized score landscape. The dashed line is the acceptance threshold J = 1.")


def show_stages(run: dict) -> None:
    case, noise, method = run["case_id"], run["noise_pct"], run["method"]
    st.markdown("## Recorded decision")
    classification = run["classification"]
    if classification:
        st.html(evidence_badge(classification))
    else:
        st.info("The report gives no classification for this seed and case combination.")
    if run["seed"] != 7:
        if classification:
            st.caption("Section 6.12 reports that the classification held across the additional neural initializations. It does not tabulate their individual estimates or losses.")
        return
    show_stage_one(case, noise)
    if method != ESTIMATION_METHODS[0]:
        st.markdown("## Stage 2 · Joint waveform refinement")
        if method == ESTIMATION_METHODS[2] and (case, noise) == ("350-1.125", 1):
            branches = report_frame(16)
            branch = st.radio("Inspect diagnostic branch", (1, 2),
                              format_func=lambda value: f"Branch {value} · ~{350 if value == 1 else 450} mm",
                              horizontal=True)
            render_dataframe(branches.loc[branches["Branch"].eq(branch)], report_precision=True)
            with st.expander("Compare both recorded branches"):
                show_report_table(16, heading=False)
        elif run["est_x_mm"] is not None:
            render_dataframe(pd.DataFrame(
                [(run["est_x_mm"], run["est_d_mm"])],
                columns=["Estimated x (mm)", "Estimated d (mm)"],
            ), report_precision=True)
            if (case, noise) == ("350-1.875", 1):
                st.caption("The frequency candidate moved from 349.693 to 349.683 mm; depth changed from 1.88019 to 1.87991 mm.")
        else:
            st.caption("The report does not tabulate branch-specific refined parameters for this selection.")
        st.caption("Local search bounds: ±10 mm in location and ±0.2 mm in depth. Per-run data loss, physics residual, and retained optimizer stage require solver output.")
    st.markdown("## Stage 3 · Withheld sensor R validation")
    values = (run["err_R_1ms_pct"], run["err_R_80ms_pct"])
    noisy_errors = REPORT_R_ERRORS.get((case, noise), (None,) * 4)[2:] if method == ESTIMATION_METHODS[2] else (None, None)
    if any(value is not None for value in (*values, *noisy_errors)):
        show_validation_errors(values, noisy_errors)
    if any(value is not None for value in values):
        st.html(
            '<div class="validation-pulses">' + "".join(
                f'<div>{pulse} ms · <strong>{value:.3f}%</strong> {evidence_badge("Pass" if value <= 5 else "Fail")}</div>'
                for pulse, value in zip(PULSES, values, strict=True) if value is not None
            ) + "</div>"
        )
        st.caption("Pass criterion: relative RMS error ≤ 5% against the clean reference, per pulse.")
    else:
        st.caption("A selected clean-reference R error is unavailable for this record. Ambiguous fits retain diagnostics for each branch.")
    for pulse, error in zip(PULSES, noisy_errors, strict=True):
        if error is not None:
            st.caption(f"Reported comparison with noisy R at {pulse} ms: {error:.3f}%.")
    if method == ESTIMATION_METHODS[2] and (case, noise) == ("350-1.875", 1):
        with st.expander("Original validation waveform from the report"):
            show_report_figure(12, "Recorded ANSYS reference and fitted acceleration at R for both pulses.")
    with st.expander("Report-level validation comparisons"):
        show_report_table(17)
        show_report_table(19)


def screen_solver() -> None:
    controls, output = st.columns([0.75, 1.25])
    with controls, st.container(key="panel-studio-solver-controls"):
        st.markdown("## Diagnostic inputs")
        target = st.radio("Target source", ("Benchmark case", "Custom target"), horizontal=True)
        case = case_picker("solver_case") if target == "Benchmark case" else None
        if case is None:
            st.number_input("Target centre (mm)", min_value=0.0, max_value=800.0, value=350.0)
            st.number_input("Target depth (mm)", min_value=0.0, max_value=2.25, value=1.875, step=0.005)
        noise = st.selectbox("Input noise (%)", NOISE_LEVELS, index=1)
        method = st.selectbox("Estimation method", ESTIMATION_METHODS, index=2)
        if method == ESTIMATION_METHODS[2]:
            seed = st.selectbox("Neural seed", (7, 19, 31))
            st.number_input("Recorded physics loss weight λₚ", value=1_000_000, disabled=True)
            st.caption("Report schedule: 40 Adam steps and up to 160 L-BFGS iterations.")
        else:
            seed = 7
        st.caption("Benchmark replay uses recorded evidence. Custom identification will need the live solver.")
        if st.button("Load report diagnostic", type="primary", disabled=case is None):
            entry = make_report_replay(case, noise, seed, method)
            st.session_state.audit_records.append(entry)
            st.session_state.latest_replay = entry
    with output, st.container(key="panel-studio-solver-output"):
        replay = st.session_state.latest_replay
        if case is None:
            st.info("Custom target controls are ready for the future solver integration.")
        elif not replay or (case, noise, seed, method) != (
            replay["case_id"], replay["noise_pct"], replay["seed"], replay["method"],
        ):
            st.info("Load a benchmark diagnostic to inspect its frequency decision, refinement, and validation.")
        else:
            show_stages(replay)


def screen_verification() -> None:
    convergence, sweep, figures = st.tabs(["Convergence", "Frequency shifts", "Mesh figures"])
    with convergence, st.container(key="panel-studio-verification"):
        show_report_table(6)
        st.caption("Both mesh frequency changes are below the report’s 0.01% threshold.")
        st.markdown("## Time-step sensitivity")
        data = report_frame(10)
        plot = go.Figure()
        for name, color in (("Intact beam (%)", PLOT_PRIMARY), ("Notched beam (%)", PLOT_DAMAGE)):
            plot.add_scatter(
                x=data["Fine step (µs)"], y=data[name], name=name, mode="lines+markers",
                line=dict(color=color, width=2), customdata=data["Coarse step (µs)"],
                hovertemplate="%{customdata:g} → %{x:g} µs<br>%{y:g}%<extra>%{fullData.name}</extra>",
            )
        plot.add_hline(y=1, line_dash="dash", line_color=PLOT_REFERENCE, annotation_text="1% criterion")
        plot.update_xaxes(title_text="Finer step in pair (µs)", type="log", autorange="reversed")
        plot.update_yaxes(title_text="Acceleration change (%)", type="log")
        st.plotly_chart(clean_plot_layout(plot, height=310), width="stretch", theme=None)
        st.caption("The first comparison is 200 → 100 µs. Both geometries first passed at 6.25 → 3.125 µs.")
        show_report_table(10, heading=False)
        show_report_table(11)
    with sweep, st.container(key="panel-studio-shifts"):
        case = case_picker("verification_case")
        modes = st.multiselect("Bending modes", (1, 2, 3, 4, 5), default=(1, 2, 3, 4, 5))
        if case == "350-1.875":
            data = report_frame(14)
            selection = data.loc[data["Bending mode"].isin(modes)]
            if not selection.empty:
                report_chart(selection, "Bending mode", (("Decrease (%)", "Recorded decrease", PLOT_DAMAGE),),
                             "Decrease from intact (%)", bars=True)
            render_dataframe(selection, report_precision=True)
            st.caption("Table 14 gives this five-mode comparison. The full location/depth frequency sweep requires the original ANSYS exports.")
        elif case == "intact":
            render_dataframe(report_frame(4).loc[lambda table: table["Bending mode"].isin(modes)], report_precision=True)
            st.caption("Table 4 is the intact baseline.")
        else:
            st.info("This geometry is in the benchmark matrix. The report does not provide a complete mode-by-mode frequency shift for it.")
        with st.expander("Intact frequencies and vertical mode selection"):
            show_report_table(4)
            show_report_table(7)
    with figures, st.container(key="panel-studio-mesh"):
        st.markdown("## Local geometry at the 350 mm × 1.875 mm notch")
        show_engineering_figure(plot_notch_detail(1.875), "ansys-notch-section")
        st.caption("Dimensioned drawing of the reported notch. The views use different horizontal scales.")
        st.markdown("## Mesh refinement")
        show_mesh_refinement()
        st.markdown("## Vertical mode selection")
        show_mode_selection()
        with st.expander("Original ANSYS views from the report"):
            show_report_figure(3, "APDL mesh at the 350 mm × 1.875 mm notch.")
            show_report_figure(4, "The full-width rectangular notch.")
            show_report_figure(5, "First bending mode of the deeper notch.")


def screen_audit() -> None:
    with st.container(key="panel-studio-audit"):
        st.markdown("## Session diagnostics")
        entries = st.session_state.audit_records
        if not entries:
            st.info("Load a diagnostic in Two-Stage PINN Solver to start the session audit.")
            return
        frame = pd.DataFrame(entries, columns=AUDIT_FIELDS)
        render_dataframe(frame, report_precision=True)
        st.caption("Each row is a report replay initiated in this browser session. Blank fields denote values unavailable from the report.")
        export_payload(frame, "notch_diagnostics_audit", "audit", key="audit_export")
        known = {case: x for case, (x, _, _) in BENCHMARK_CASES.items()}
        paired = frame.assign(known_x_mm=frame["case_id"].map(known)).dropna(subset=["known_x_mm", "est_x_mm"])
        if not paired.empty:
            limits = np.array([paired["known_x_mm"].min() - 5, paired["known_x_mm"].max() + 5])
            fig = go.Figure()
            fig.add_scatter(x=limits, y=limits + 0.5, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=limits, y=limits - 0.5, mode="lines", line=dict(width=0), fill="tonexty",
                            fillcolor="rgba(16, 185, 129, 0.15)", name="±0.5 mm", hoverinfo="skip")
            fig.add_scatter(x=limits, y=limits, mode="lines", line=dict(color=PLOT_REFERENCE, dash="dash"), name="Parity")
            fig.add_scatter(x=paired["known_x_mm"], y=paired["est_x_mm"], mode="markers", text=paired["case_id"],
                            marker=dict(color=PLOT_PRIMARY, size=9), name="Recorded estimate")
            fig.update_xaxes(title_text="Known location (mm)")
            fig.update_yaxes(title_text="Estimated location (mm)")
            st.plotly_chart(clean_plot_layout(fig, height=300), width="stretch", theme=None)
        with st.expander("Reset session audit"):
            if st.button("Clear session audit"):
                st.session_state.audit_records = []
                st.session_state.latest_replay = None
                st.rerun()


def main() -> None:
    st.session_state.setdefault("database_records", [])
    st.session_state.setdefault("signal_records", pd.DataFrame(columns=SIGNAL_FIELDS))
    st.session_state.setdefault("audit_records", [])
    st.session_state.setdefault("latest_replay", None)
    screens = (
        screen_overview, screen_physics, screen_signals, screen_solver, screen_verification, screen_audit,
    )
    with st.sidebar:
        st.html(
            """
            <div class="sidebar-brand">
                <div class="brand-name">PINN-SHM</div>
                <div class="brand-description">Cantilever notch diagnostics</div>
            </div>
            """
        )
        selection = st.radio(
            "Workspace navigation", tuple(SCREENS), label_visibility="collapsed", width="stretch",
        )
        st.html(
            """
            <div class="sidebar-system">
                <div class="system-label">Report specimen</div>
                <div class="system-values">L=0.80 m · E=205 GPa</div>
            </div>
            """
        )
    render_page_header(selection)
    screens[tuple(SCREENS).index(selection)]()


if __name__ == "__main__":
    main()
