"""Layout helpers for the Streamlit compact dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st


def configure_page() -> None:
    """Configure Streamlit page settings."""
    st.set_page_config(page_title="APP Turbine Monitor", layout="wide")


def inject_css() -> None:
    """Inject compact dashboard styling."""
    st.markdown(
        """
        <style>
        :root {
            --app-bg: #edf1f5;
            --panel-bg: #ffffff;
            --panel-border: #d7dee7;
            --header-blue: #8fb1d0;
            --header-blue-dark: #6d91b4;
            --text-main: #16222e;
            --text-soft: #637487;
            --accent-green: #63b65d;
            --accent-blue: #2f77b7;
            --accent-orange: #f3a650;
        }
        .block-container {
            max-width: none;
            padding-top: 3.25rem;
            padding-right: 1.2rem;
            padding-bottom: 2rem;
            padding-left: 1.2rem;
        }
        .stApp {
            background: var(--app-bg);
            color: var(--text-main);
            color-scheme: light;
            font-family: "Bahnschrift", "Segoe UI", sans-serif;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--panel-bg);
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            padding: 10px 12px;
        }
        .stApp,
        .stApp p,
        .stApp span,
        .stApp label,
        .stMarkdown,
        div[data-testid="stMarkdownContainer"],
        div[data-testid="stCaptionContainer"],
        div[data-testid="stWidgetLabel"],
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricDelta"] {
            color: var(--text-main) !important;
        }
        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--text-main) !important;
        }
        h1 {
            font-size: 1.65rem;
            margin-bottom: 0.1rem;
        }
        h2 {
            font-size: 1.05rem;
            margin-top: 0.35rem;
        }
        .top-shell {
            background: linear-gradient(180deg, var(--header-blue), var(--header-blue-dark));
            border: 1px solid #7ea4c7;
            border-radius: 8px;
            margin-bottom: 0.9rem;
            padding: 14px 18px 12px;
        }
        .top-shell-inner {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 20px;
            flex-wrap: wrap;
        }
        .app-title-group {
            display: flex;
            flex-direction: column;
            gap: 0;
            flex: 1 1 560px;
        }
        .app-title {
            color: #f8fbff;
            font-size: 2.48rem;
            font-weight: 700;
            line-height: 1.15;
            text-transform: uppercase;
        }
        .top-status-group {
            display: flex;
            flex: 0 1 420px;
            flex-direction: column;
            align-items: flex-end;
            gap: 4px;
            margin-top: 0.15rem;
        }
        .top-shell .status-line,
        .top-shell .status-line span,
        .top-shell .status-label,
        .top-shell .status-value {
            color: #ffffff !important;
        }
        .status-line {
            color: #f5f9ff !important;
            font-size: 0.83rem;
            line-height: 1.35;
            text-align: right;
        }
        .status-line-server {
            align-items: center;
            display: inline-flex;
            gap: 8px;
            justify-content: flex-end;
        }
        .status-label {
            color: #eaf3fc !important;
            font-weight: 700;
            margin-right: 0.35rem;
        }
        .status-value {
            color: #ffffff !important;
        }
        .status-led {
            border-radius: 999px;
            display: inline-block;
            height: 10px;
            width: 10px;
        }
        .status-led-live {
            background: #7add67;
            box-shadow: 0 0 0 4px rgba(122, 221, 103, 0.16);
        }
        .status-led-off {
            background: #d7dde5;
        }
        @media (max-width: 980px) {
            .top-status-group {
                align-items: flex-start;
            }
            .status-line {
                text-align: left;
            }
        }
        .dashboard-panel {
            background: var(--panel-bg);
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            padding: 10px 12px;
            height: 100%;
        }
        .panel-title {
            color: #617282;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
            text-transform: uppercase;
        }
        .panel-title-large {
            font-size: 1.85rem;
            letter-spacing: 0;
            line-height: 1.05;
            margin-bottom: 0.7rem;
        }
        .overview-summary-row {
            display: grid;
            gap: 12px;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            margin-bottom: 0.85rem;
        }
        .overview-summary-card {
            background: #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            min-height: 92px;
            padding: 10px 12px;
        }
        .overview-summary-label {
            color: #516171;
            font-size: 1rem;
            line-height: 1.15;
            margin-bottom: 0.28rem;
        }
        .overview-summary-value {
            color: var(--text-main);
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.05;
        }
        .overview-summary-value.good {
            color: #237b39;
        }
        .overview-summary-value.warn {
            color: #a66312;
        }
        .overview-map {
            min-height: 470px;
            position: relative;
        }
        .overview-image-wrap {
            display: flex;
            justify-content: center;
            padding: 0.8rem 0 0.2rem;
        }
        .overview-image-wrap img {
            display: block;
            max-width: 86%;
            width: 86%;
        }
        .overview-box {
            background: rgba(255, 255, 255, 0.98);
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            box-shadow: 0 6px 20px rgba(28, 45, 66, 0.06);
            min-width: 132px;
            padding: 6px 8px;
            position: absolute;
        }
        .overview-box-row + .overview-box-row {
            border-top: 1px solid #e6edf4;
            margin-top: 0.34rem;
            padding-top: 0.34rem;
        }
        .overview-box-label {
            color: #5c6d7d;
            font-size: 0.65rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.18rem;
            text-transform: uppercase;
        }
        .overview-box-value {
            color: var(--text-main);
            font-size: 0.95rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .overview-box-0 { left: 1.8%; top: 5%; width: 124px; }
        .overview-box-1 { left: calc(1.8% - 42px); top: 41%; width: 150px; }
        .overview-box-2 { left: calc(13% - 18px); top: calc(16% - 58px); width: 158px; }
        .overview-box-3 { left: 36%; top: 14%; width: 160px; }
        .overview-box-4 { left: 60%; top: 16%; width: 160px; }
        .overview-box-5 { right: calc(24% - 88px); top: 18%; width: 138px; }
        .overview-box-6 { right: -0.5%; top: 46%; width: 154px; }
        .overview-box-7 { left: 3%; top: 77%; width: 170px; }
        .overview-box-8 { left: 23%; top: 77%; width: 168px; }
        .overview-box-9 { left: 42%; top: 77%; width: 170px; }
        .overview-box-10 { left: 61%; top: 77%; width: 162px; }
        .overview-box-11 { right: 1%; top: 77%; width: 158px; }
        @media (max-width: 1300px) {
            .overview-box { transform: scale(0.94); transform-origin: top left; }
        }
        @media (max-width: 1080px) {
            .app-title {
                font-size: 1.95rem;
            }
            .overview-summary-row {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .overview-summary-value {
                font-size: 1.65rem;
            }
            .overview-map {
                min-height: auto;
            }
            .overview-image-wrap {
                padding-top: 0.25rem;
            }
            .overview-image-wrap img {
                max-width: 100%;
                width: 100%;
            }
            .overview-box {
                margin-bottom: 0.6rem;
                position: static;
                transform: none;
                width: 100%;
            }
        }
        @media (max-width: 760px) {
            .block-container {
                padding-top: 2.6rem;
                padding-right: 0.7rem;
                padding-left: 0.7rem;
            }
            .top-shell {
                padding: 12px 14px 10px;
            }
            .top-shell-inner {
                gap: 12px;
            }
            .app-title {
                font-size: 1.55rem;
                line-height: 1.08;
            }
            .top-status-group {
                flex-basis: 100%;
                width: 100%;
            }
            .overview-summary-row {
                grid-template-columns: 1fr;
            }
            .panel-title-large {
                font-size: 1.45rem;
            }
            .overview-summary-value {
                font-size: 1.4rem;
            }
            .overview-box-label {
                font-size: 0.8rem;
            }
            .overview-box-value {
                font-size: 1.15rem;
            }
        }
        .zone-card {
            background: #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            margin-bottom: 0.55rem;
            padding: 9px 10px;
        }
        .zone-card:last-child {
            margin-bottom: 0;
        }
        .zone-label {
            color: #617282;
            font-size: 0.72rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }
        .zone-value {
            color: var(--text-main);
            font-size: 1.08rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .zone-meta {
            color: var(--text-soft);
            font-size: 0.76rem;
            margin-top: 0.22rem;
        }
        .section-title {
            color: #415363;
            font-size: 0.78rem;
            font-weight: 700;
            margin: 0.15rem 0 0.4rem;
            text-transform: uppercase;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            padding: 10px 12px;
        }
        div[data-testid="stMetric"] label {
            color: #516171 !important;
        }
        div[data-testid="stMetricValue"] {
            color: var(--text-main) !important;
            font-weight: 700;
        }
        .compact-metric-card {
            background: #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            min-height: 92px;
            padding: 10px 12px 8px;
        }
        .compact-metric-label {
            color: #516171;
            font-size: 0.96rem;
            line-height: 1.15;
            margin-bottom: 0.28rem;
        }
        .compact-metric-value {
            color: var(--text-main);
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.05;
        }
        .compact-metric-value--model {
            font-size: 1.55rem;
            white-space: nowrap;
        }
        .compact-metric-note {
            color: var(--text-soft);
            font-size: 0.72rem;
            line-height: 1.2;
            margin-top: 0.38rem;
        }
        .small-note {
            color: var(--text-soft);
            font-size: 1.13rem;
        }
        .history-selected-chip {
            align-items: center;
            background: #edf4fb;
            border: 1px solid #c7d8ea;
            border-radius: 999px;
            color: #29425b;
            display: flex;
            gap: 10px;
            justify-content: space-between;
            margin-bottom: 6px;
            min-height: 32px;
            padding: 0.35rem 0.85rem;
            width: 100%;
            box-sizing: border-box;
        }
        .history-selected-chip:last-child {
            margin-bottom: 0;
        }
        .history-selected-text {
            color: #29425b;
            flex: 1 1 auto;
            font-size: 0.95rem;
            min-width: 0;
            overflow: hidden;
            text-overflow: clip;
            white-space: nowrap;
        }
        div[data-testid="stNumberInput"] > div {
            background: #ffffff !important;
            border: 1px solid var(--panel-border) !important;
            border-radius: 8px !important;
        }
        div[data-testid="stNumberInput"] input {
            background: #ffffff !important;
            color: var(--text-main) !important;
        }
        .history-footer-row {
            align-items: center;
            display: flex;
            gap: 12px;
            justify-content: space-between;
            margin-top: 0.35rem;
        }
        .history-popover-wrap {
            display: flex;
            justify-content: flex-end;
        }
        div[data-testid="stSelectbox"] > div[data-baseweb="select"] > div {
            background: #ffffff !important;
            border: 1px solid var(--panel-border) !important;
            border-radius: 8px !important;
            box-shadow: none !important;
            min-height: 34px !important;
        }
        div[data-testid="stSelectbox"] * {
            color: var(--text-main) !important;
        }
        div[data-testid="stSelectbox"] label,
        div[data-testid="stSelectbox"] [data-baseweb="select"] * {
            font-size: 1.12rem !important;
        }
        div[data-testid="stButton"] > button {
            background: #edf4fb !important;
            border: 1px solid #c7d8ea !important;
            border-radius: 999px !important;
            color: #29425b !important;
            font-size: 0.92rem !important;
            font-weight: 700 !important;
            min-height: 32px !important;
            padding: 0.1rem 0.65rem !important;
        }
        div[data-testid="stButton"] > button:hover {
            background: #e2eef9 !important;
            border-color: #8fb1d0 !important;
            color: #17314a !important;
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background: #8fb1d0 !important;
            border-color: #8fb1d0 !important;
            color: #ffffff !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background: #7ea4c7 !important;
            border-color: #7ea4c7 !important;
            color: #ffffff !important;
        }
        div[data-testid="stButton"] > button:disabled,
        div[data-testid="stButton"] > button[disabled] {
            background: #f2f6fa !important;
            border-color: #d7dee7 !important;
            color: #93a4b3 !important;
            opacity: 1 !important;
        }
        .zone-panel {
            background: var(--panel-bg);
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            margin-bottom: 0.9rem;
            padding: 10px 12px;
        }
        .zone-panel-row {
            padding: 0.7rem 0.1rem;
        }
        .zone-panel-row + .zone-panel-row {
            border-top: 1px solid #e6edf4;
        }
        .zone-panel-row .zone-label {
            margin-bottom: 0.28rem;
        }
        .dt-summary-line {
            color: var(--text-soft);
            font-size: 0.9rem;
            margin: 0.2rem 0 0.8rem;
        }
        .dt-hero {
            background: linear-gradient(180deg, #fdfefe, #f7fafc);
            border: 1px solid #e3ebf2;
            border-radius: 8px;
            margin-bottom: 0.95rem;
            min-height: 430px;
            overflow: hidden;
            padding: 0.75rem 0.9rem;
            position: relative;
        }
        .dt-hero-image-wrap {
            display: flex;
            justify-content: center;
            padding: 0.85rem 0 0.35rem;
        }
        .dt-hero-image-wrap img {
            display: block;
            max-width: 78%;
            width: 78%;
        }
        .dt-hero-card {
            background: rgba(255, 255, 255, 0.98);
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            box-shadow: 0 8px 24px rgba(28, 45, 66, 0.06);
            min-width: 164px;
            padding: 0.55rem 0.7rem;
            position: absolute;
        }
        .dt-hero-card-title {
            color: #5a6b7c;
            font-size: 0.72rem;
            font-weight: 700;
            margin-bottom: 0.28rem;
            text-transform: uppercase;
        }
        .dt-hero-item + .dt-hero-item {
            border-top: 1px solid #e6edf4;
            margin-top: 0.35rem;
            padding-top: 0.35rem;
        }
        .dt-hero-item-label {
            color: #6b7b8c;
            font-size: 0.7rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.15rem;
            text-transform: uppercase;
        }
        .dt-hero-item-value {
            color: var(--text-main);
            font-size: 1rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .dt-hero-card-0 { left: 1.8%; top: 5%; width: 138px; }
        .dt-hero-card-1 { left: 8.5%; top: 31%; width: 178px; }
        .dt-hero-card-2 { left: 35%; top: 13%; width: 178px; }
        .dt-hero-card-3 { left: 57%; top: 14%; width: 176px; }
        .dt-hero-card-4 { right: 17%; top: 18%; width: 150px; }
        .dt-hero-card-5 { right: 1.8%; top: 47%; width: 158px; }
        .dt-hero-card-6 { left: 44%; bottom: 6%; width: 156px; }
        .dt-hero-card-7 { left: 20%; bottom: 6%; width: 156px; }
        .dt-hero-card-8 { left: 62%; bottom: 6%; width: 156px; }
        .dt-hero-card-9 { right: 1.8%; bottom: 6%; width: 156px; }
        .dt-grid {
            display: grid;
            gap: 12px;
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .dt-zone-card {
            background: #ffffff;
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            padding: 0.48rem 0.52rem 0.36rem;
        }
        .dt-zone-header {
            align-items: baseline;
            display: flex;
            gap: 8px;
            justify-content: space-between;
            margin-bottom: 0.5rem;
        }
        .dt-zone-title {
            color: #445667;
            font-size: 1.08rem;
            font-weight: 700;
            text-transform: uppercase;
        }
        .dt-zone-caption {
            color: var(--text-soft);
            font-size: 0.71rem;
        }
        .dt-range-row {
            padding: 0.3rem 0;
        }
        .dt-range-row + .dt-range-row {
            border-top: 1px solid #e6edf4;
        }
        .dt-range-head {
            align-items: baseline;
            display: flex;
            gap: 8px;
            justify-content: space-between;
            margin-bottom: 0.28rem;
        }
        .dt-range-label {
            color: #4d6072;
            font-size: 0.84rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .dt-range-expected {
            color: var(--text-main);
            font-size: 0.95rem;
            font-weight: 700;
            text-align: right;
            white-space: nowrap;
        }
        .dt-range-track {
            background: #edf2f7;
            border-radius: 999px;
            height: 8px;
            margin: 0.18rem 0 0.3rem;
            overflow: visible;
            position: relative;
        }
        .dt-range-band {
            background: linear-gradient(90deg, #d6e5f2, #9ec2de);
            border-radius: 999px;
            height: 8px;
            left: 8%;
            position: absolute;
            right: 8%;
            top: 0;
        }
        .dt-range-marker {
            background: #2f77b7;
            border: 2px solid #ffffff;
            border-radius: 999px;
            box-shadow: 0 2px 6px rgba(47, 119, 183, 0.22);
            height: 14px;
            position: absolute;
            top: 50%;
            transform: translate(-50%, -50%);
            width: 14px;
        }
        .dt-range-meta {
            color: var(--text-soft);
            display: flex;
            font-size: 0.76rem;
            justify-content: space-between;
        }
        @media (min-width: 1800px) {
            .dt-grid {
                grid-template-columns: repeat(7, minmax(0, 1fr));
            }
        }
        @media (max-width: 1799px) {
            .dt-grid {
                grid-template-columns: repeat(4, minmax(0, 1fr));
            }
        }
        @media (max-width: 1600px) {
            .dt-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }
        @media (max-width: 1440px) {
            .dt-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 1260px) {
            .dt-hero-card { transform: scale(0.95); transform-origin: top left; }
        }
        @media (max-width: 1080px) {
            .dt-grid {
                grid-template-columns: 1fr;
            }
            .dt-hero {
                min-height: auto;
            }
            .dt-hero-image-wrap img {
                max-width: 100%;
                width: 100%;
            }
            .dt-hero-card {
                margin-bottom: 0.6rem;
                position: static;
                transform: none;
                width: 100%;
            }
        }
        .app-footer {
            background: linear-gradient(180deg, var(--header-blue), var(--header-blue-dark));
            border: 1px solid #7ea4c7;
            border-radius: 8px;
            margin-top: 1rem;
            padding: 10px 18px;
        }
        .app-footer-inner {
            align-items: center;
            display: flex;
            justify-content: space-between;
            position: relative;
            min-height: 28px;
        }
        .footer-author {
            color: #ffffff !important;
            font-size: 0.92rem;
            font-weight: 600;
            text-align: left;
            z-index: 1;
        }
        .footer-course {
            color: #ffffff !important;
            font-size: 0.92rem;
            font-weight: 600;
            margin-left: auto;
            text-align: right;
            z-index: 1;
        }
        .footer-project {
            color: #ffffff !important;
            font-size: 0.92rem;
            left: 50%;
            max-width: 70%;
            position: absolute;
            text-align: center;
            top: 50%;
            transform: translate(-50%, -50%);
            width: max-content;
        }
        @media (max-width: 980px) {
            .app-footer-inner {
                align-items: flex-start;
                flex-direction: column;
                gap: 8px;
            }
            .footer-course {
                margin-left: 0;
                text-align: left;
            }
            .footer-project {
                left: auto;
                max-width: 100%;
                position: static;
                text-align: left;
                transform: none;
                width: auto;
            }
        }
        .footer-status-group {
            display: flex;
            gap: 14px 24px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_header(
    *,
    status: dict[str, Any],
    latest: dict[str, Any],
    raw_summary: dict[str, Any],
    server_base_url: str,
) -> None:
    """Render the industrial top header."""
    server_ok = status.get("status") == "ok"
    connected_text = "Conectado" if server_ok else "No conectado"
    last_seen = latest.get("last_valid_record_at") or latest.get("timestamp")
    if last_seen:
        last_seen_text = _format_utc(last_seen)
    else:
        last_seen_text = "No disponible"
    row_count = raw_summary.get("row_count")
    row_text = str(row_count) if isinstance(row_count, int) else "N/D"
    st.markdown(
        f"""
        <div class="top-shell">
          <div class="top-shell-inner">
            <div class="app-title-group">
              <div class="app-title">CONSUMER MONITORING APP GAS TURBINE</div>
            </div>
            <div class="top-status-group">
              <div class="status-line status-line-server">
                <span class="status-led {'status-led-live' if server_ok else 'status-led-off'}"></span>
                <span class="status-label">Estado del servidor:</span>
                <span class="status-value">{connected_text}</span>
              </div>
              <div class="status-line">
                <span class="status-label">IP del servidor:</span>
                <span class="status-value">{server_base_url}</span>
              </div>
              <div class="status-line">
                <span class="status-label">Fecha y hora UTC del ultimo dato:</span>
                <span class="status-value">{last_seen_text}</span>
              </div>
              <div class="status-line">
                <span class="status-label">Filas procesadas:</span>
                <span class="status-value">{row_text}</span>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_panel_header(title: str, *, large: bool = False) -> None:
    """Render a compact panel title."""
    css_class = "panel-title panel-title-large" if large else "panel-title"
    st.markdown(f'<div class="{css_class}">{title}</div>', unsafe_allow_html=True)


def render_overview_summary(cards: list[dict[str, str]]) -> None:
    """Render the four overview summary cards."""
    html_cards = []
    for card in cards:
        tone = card.get("tone", "")
        tone_class = f" {tone}" if tone else ""
        html_cards.append(
            f'<div class="overview-summary-card">'
            f'<div class="overview-summary-label">{card["label"]}</div>'
            f'<div class="overview-summary-value{tone_class}">{card["value"]}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="overview-summary-row">{"".join(html_cards)}</div>',
        unsafe_allow_html=True,
    )


def render_overview_map(image_data_uri: str, boxes: list[dict[str, Any]]) -> None:
    """Render the turbine image with positioned data boxes."""
    box_html = []
    for box in boxes:
        rows_html = []
        for row in box["rows"]:
            rows_html.append(
                f'<div class="overview-box-row">'
                f'<div class="overview-box-label">{row["label"]}</div>'
                f'<div class="overview-box-value">{row["value"]}</div>'
                f"</div>"
            )
        box_html.append(
            f'<div class="overview-box overview-box-{box["slot"]}">{"".join(rows_html)}</div>'
        )
    st.markdown(
        f"""
        <div class="overview-map">
          <div class="overview-image-wrap">
            <img src="{image_data_uri}" alt="Gas turbine diagram" />
          </div>
          {''.join(box_html)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_zone_panel(title: str, rows: list[dict[str, str]]) -> None:
    """Render one unified zone panel with integrated rows."""
    rows_html = []
    for row in rows:
        rows_html.append(
            (
                f'<div class="zone-panel-row">'
                f'<div class="zone-label">{row["title"]}</div>'
                f'<div class="zone-value">{row["value"]}</div>'
                f'<div class="zone-meta">{row["meta"]}</div>'
                f"</div>"
            )
        )
    st.markdown(
        f'<div class="zone-panel"><div class="panel-title">{title}</div>{"".join(rows_html)}</div>',
        unsafe_allow_html=True,
    )


def render_zone_card(title: str, value: str, meta: str) -> None:
    """Render one compact value card used around the turbine."""
    st.markdown(
        f"""
        <div class="zone-card">
          <div class="zone-label">{title}</div>
          <div class="zone-value">{value}</div>
          <div class="zone-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_bottom_footer(
) -> None:
    """Render the bottom footer."""
    st.markdown(
        """
        <div class="app-footer">
          <div class="app-footer-inner">
            <div class="footer-author">CEIABD - Curso 2025/2026</div>
            <div class="footer-project">Desarrollo de un modelo predictivo para turbina de gas a partir del analisis de datos historicos de operacion.</div>
            <div class="footer-course">Benjamin Jimenez Yu</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_utc(value: str) -> str:
    """Format ISO timestamps as UTC display values."""
    return value.replace("T", " ").replace("+00:00", "").replace("Z", "")
