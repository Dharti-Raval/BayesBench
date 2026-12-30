"""BayesBench — Bayesian experimentation (Streamlit dashboard).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from numbers import Real
from textwrap import dedent
from typing import Any

import streamlit as st
from dataclasses import asdict
import research_ui as lab
from research_reports import csv_summary
from experiments import prior_from_mean

from bayes_engine import BayesianAnalysis, run_analysis
from decision_engine import ACTION_TITLES, Recommendation, recommend
from reporting import build_markdown_report
from robustness import DecisionRobustnessResult, evaluate_decision_robustness
from sensitivity import PriorSensitivityResult, analyze_prior_sensitivity
from utils import (
    EXAMPLE_INPUTS,
    MAX_MC_SAMPLES,
    MAX_PRIOR_PARAMETER,
    MIN_MC_SAMPLES,
    MIN_PRIOR_PARAMETER,
    ValidationError,
    build_report,
    export_report_json,
    report_filename,
    validate_inputs,
)
from visualizations import (
    CHART_CONFIG,
    credible_interval_chart,
    decision_robustness_chart,
    difference_distribution_chart,
    posterior_distribution_chart,
    prior_sensitivity_chart,
)

PAGE_TITLE = "BayesBench · Bayesian A/B Testing"

WIDGET_DEFAULTS: dict[str, Any] = {
    "bb_visitors_a": EXAMPLE_INPUTS["visitors_a"],
    "bb_conversions_a": EXAMPLE_INPUTS["conversions_a"],
    "bb_visitors_b": EXAMPLE_INPUTS["visitors_b"],
    "bb_conversions_b": EXAMPLE_INPUTS["conversions_b"],
    "bb_prior_alpha": EXAMPLE_INPUTS["prior_alpha"],
    "bb_prior_beta": EXAMPLE_INPUTS["prior_beta"],
    "bb_confidence": EXAMPLE_INPUTS["confidence_threshold"],
    "bb_rope_pp": EXAMPLE_INPUTS["rope_threshold"] * 100.0,
    "bb_mc_samples": EXAMPLE_INPUTS["mc_samples"],
    "bb_seed": EXAMPLE_INPUTS["seed"],
    "bb_show_sensitivity": True,
    "bb_show_robustness": True,
}

# --- Theme tokens --------------------------------------------------------------

_UI_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "BG": "#F4F6FB",
        "SURFACE": "#FFFFFF",
        "SURFACE_ALT": "#F8FAFC",
        "SIDEBAR": "#FFFFFF",
        "TEXT": "#0F172A",
        "TEXT_SECONDARY": "#475569",
        "MUTED": "#64748B",
        "FAINT": "#94A3B8",
        "BORDER": "#E2E8F0",
        "BORDER_STRONG": "#CBD5E1",
        "INPUT_BG": "#FFFFFF",
        "PRIMARY": "#4F46E5",
        "PRIMARY_SOLID": "#4F46E5",
        "PRIMARY_SOLID_HOVER": "#4338CA",
        "PRIMARY_SOFT": "rgba(79, 70, 229, 0.09)",
        "PRIMARY_RING": "rgba(79, 70, 229, 0.16)",
        "COLOR_A": "#4F46E5",
        "COLOR_B": "#0D9488",
        "SHADOW": "0 1px 2px rgba(15, 23, 42, 0.03), 0 14px 36px rgba(15, 23, 42, 0.05)",
        "SHADOW_SM": "0 1px 2px rgba(15, 23, 42, 0.03)",
        "TONE_A": "#4F46E5",
        "TONE_A_TEXT": "#4338CA",
        "TONE_A_SOFT": "rgba(79, 70, 229, 0.10)",
        "TONE_B": "#0D9488",
        "TONE_B_TEXT": "#0F766E",
        "TONE_B_SOFT": "rgba(13, 148, 136, 0.10)",
        "TONE_COLLECT": "#D97706",
        "TONE_COLLECT_TEXT": "#B45309",
        "TONE_COLLECT_SOFT": "rgba(217, 119, 6, 0.12)",
        "TONE_NEUTRAL": "#64748B",
        "TONE_NEUTRAL_TEXT": "#475569",
        "TONE_NEUTRAL_SOFT": "rgba(100, 116, 139, 0.12)",
        "DANGER_BG": "#FEF2F2",
        "DANGER_BORDER": "#FECACA",
        "DANGER_TEXT": "#B91C1C",
        "DOWNLOAD_SHADOW": "0 10px 22px rgba(79, 70, 229, 0.22)",
    },
    "dark": {
        "BG": "#0A0F1C",
        "SURFACE": "#111827",
        "SURFACE_ALT": "#0D1526",
        "SIDEBAR": "#0D1424",
        "TEXT": "#F1F5F9",
        "TEXT_SECONDARY": "#CBD5E1",
        "MUTED": "#94A3B8",
        "FAINT": "#64748B",
        "BORDER": "rgba(148, 163, 184, 0.16)",
        "BORDER_STRONG": "rgba(148, 163, 184, 0.28)",
        "INPUT_BG": "#0F1728",
        "PRIMARY": "#818CF8",
        "PRIMARY_SOLID": "#5B5BD6",
        "PRIMARY_SOLID_HOVER": "#6D6EE6",
        "PRIMARY_SOFT": "rgba(129, 140, 248, 0.13)",
        "PRIMARY_RING": "rgba(129, 140, 248, 0.22)",
        "COLOR_A": "#818CF8",
        "COLOR_B": "#2DD4BF",
        "SHADOW": "0 1px 2px rgba(0, 0, 0, 0.35), 0 18px 44px rgba(0, 0, 0, 0.24)",
        "SHADOW_SM": "0 1px 2px rgba(0, 0, 0, 0.30)",
        "TONE_A": "#818CF8",
        "TONE_A_TEXT": "#C7D2FE",
        "TONE_A_SOFT": "rgba(129, 140, 248, 0.14)",
        "TONE_B": "#2DD4BF",
        "TONE_B_TEXT": "#99F6E4",
        "TONE_B_SOFT": "rgba(45, 212, 191, 0.12)",
        "TONE_COLLECT": "#F59E0B",
        "TONE_COLLECT_TEXT": "#FCD34D",
        "TONE_COLLECT_SOFT": "rgba(245, 158, 11, 0.13)",
        "TONE_NEUTRAL": "#94A3B8",
        "TONE_NEUTRAL_TEXT": "#CBD5E1",
        "TONE_NEUTRAL_SOFT": "rgba(148, 163, 184, 0.13)",
        "DANGER_BG": "rgba(248, 113, 113, 0.10)",
        "DANGER_BORDER": "rgba(248, 113, 113, 0.30)",
        "DANGER_TEXT": "#FCA5A5",
        "DOWNLOAD_SHADOW": "0 10px 24px rgba(0, 0, 0, 0.35)",
    },
}

_CSS_TEMPLATE = """
<style>


:root {
  --bb-bg: __BG__;
  --bb-surface: __SURFACE__;
  --bb-surface-alt: __SURFACE_ALT__;
  --bb-sidebar: __SIDEBAR__;
  --bb-text: __TEXT__;
  --bb-text-secondary: __TEXT_SECONDARY__;
  --bb-muted: __MUTED__;
  --bb-faint: __FAINT__;
  --bb-border: __BORDER__;
  --bb-border-strong: __BORDER_STRONG__;
  --bb-input-bg: __INPUT_BG__;
  --bb-primary: __PRIMARY__;
  --bb-primary-solid: __PRIMARY_SOLID__;
  --bb-primary-solid-hover: __PRIMARY_SOLID_HOVER__;
  --bb-primary-soft: __PRIMARY_SOFT__;
  --bb-primary-ring: __PRIMARY_RING__;
  --bb-color-a: __COLOR_A__;
  --bb-color-b: __COLOR_B__;
  --bb-shadow: __SHADOW__;
  --bb-shadow-sm: __SHADOW_SM__;
  --bb-tone-a: __TONE_A__;
  --bb-tone-a-text: __TONE_A_TEXT__;
  --bb-tone-a-soft: __TONE_A_SOFT__;
  --bb-tone-b: __TONE_B__;
  --bb-tone-b-text: __TONE_B_TEXT__;
  --bb-tone-b-soft: __TONE_B_SOFT__;
  --bb-tone-collect: __TONE_COLLECT__;
  --bb-tone-collect-text: __TONE_COLLECT_TEXT__;
  --bb-tone-collect-soft: __TONE_COLLECT_SOFT__;
  --bb-tone-neutral: __TONE_NEUTRAL__;
  --bb-tone-neutral-text: __TONE_NEUTRAL_TEXT__;
  --bb-tone-neutral-soft: __TONE_NEUTRAL_SOFT__;
  --bb-danger-bg: __DANGER_BG__;
  --bb-danger-border: __DANGER_BORDER__;
  --bb-danger-text: __DANGER_TEXT__;
  --bb-download-shadow: __DOWNLOAD_SHADOW__;
  --bb-font: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}

html, body {
  background: var(--bb-bg) !important;
}

.stApp {
  background: var(--bb-bg) !important;
  color: var(--bb-text);
  font-family: var(--bb-font) !important;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

.stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp textarea, .stApp select {
  font-family: var(--bb-font) !important;
}

[data-testid="stDecoration"], [data-testid="stAppDeployButton"], footer {
  display: none !important;
}

[data-testid="stHeader"] {
  background: transparent !important;
}

[data-testid="stMainBlockContainer"] {
  padding: 3.25rem 2rem 4.5rem !important;
  max-width: 1320px !important;
  margin: 0 auto !important;
}
.stApp [data-testid="stMain"] [data-testid="stVerticalBlock"] {
  gap: 0.85rem !important;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
  background: var(--bb-sidebar) !important;
  border-right: 1px solid var(--bb-border);
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-left: 1rem !important;
  padding-right: 1rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 0.2rem 0 2.5rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
  padding: 1rem 0.85rem 0.3rem 1.15rem !important;
  height: auto !important;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 0.55rem !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
  gap: 0.55rem !important;
}

.bb-side-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 2px 0 14px;
}
.bb-brand-mark {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: linear-gradient(135deg, #4F46E5 0%, #6366F1 45%, #0D9488 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 6px 16px rgba(79, 70, 229, 0.25);
  flex: 0 0 auto;
}
.bb-brand-name {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--bb-text);
  line-height: 1.15;
}
.bb-brand-sub {
  font-size: 11px;
  font-weight: 500;
  color: var(--bb-muted);
  margin-top: 2px;
  letter-spacing: 0.01em;
}
.bb-side-divider {
  height: 1px;
  background: var(--bb-border);
  margin: 2px 0 3px;
}
.bb-side-heading {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.095em;
  text-transform: uppercase;
  color: var(--bb-text-secondary);
  padding: 9px 0 7px;
  line-height: 1.3;
}
.bb-side-meta {
  margin-left: auto;
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.01em;
  text-transform: none;
  color: var(--bb-muted);
  background: var(--bb-surface-alt);
  border: 1px solid var(--bb-border);
  padding: 2px 6px;
  border-radius: 999px;
  white-space: nowrap;
}
.bb-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  flex: 0 0 auto;
}
.bb-dot-a { background: var(--bb-color-a); }
.bb-dot-b { background: var(--bb-color-b); }
.bb-side-caption {
  font-size: 10.5px;
  line-height: 1.45;
  color: var(--bb-muted);
  margin-top: -2px;
}
.bb-side-caption b {
  color: var(--bb-text-secondary);
  font-weight: 600;
}

/* ---------- Inputs ---------- */
.stApp [data-testid="stSliderThumbValue"],
.stApp [data-testid="stSliderThumbValue"] p {
  color: var(--bb-text) !important;
  font-weight: 600;
}
.stApp [data-testid="stWidgetLabel"] {
  margin-bottom: 0 !important;
}
.stApp [data-testid="stWidgetLabel"] p {
  font-size: 12px !important;
  font-weight: 600 !important;
  color: var(--bb-text-secondary) !important;
  line-height: 1.3 !important;
}
.stApp [data-testid="stNumberInputContainer"] {
  background: var(--bb-input-bg) !important;
  border: 1px solid var(--bb-border-strong) !important;
  border-radius: 10px !important;
  box-shadow: none !important;
  min-height: 38px;
}
.stApp [data-testid="stNumberInputContainer"]:focus-within {
  border-color: var(--bb-primary) !important;
  box-shadow: 0 0 0 3px var(--bb-primary-ring) !important;
}
.stApp [data-testid="stNumberInputField"] {
  background: transparent !important;
  color: var(--bb-text) !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  padding: 7px 2px 7px 10px !important;
  font-variant-numeric: tabular-nums;
}
.stApp [data-testid="stNumberInputField"]::placeholder {
  color: var(--bb-faint) !important;
}
.stApp [data-testid="stNumberInputStepDown"],
.stApp [data-testid="stNumberInputStepUp"] {
  background: transparent !important;
  color: var(--bb-muted) !important;
  border: 0 !important;
}
.stApp [data-testid="stNumberInputStepDown"]:hover,
.stApp [data-testid="stNumberInputStepUp"]:hover {
  background: var(--bb-primary-soft) !important;
  color: var(--bb-primary) !important;
}

/* ---------- Buttons ---------- */
.stApp [data-testid="stButton"] button {
  border-radius: 10px !important;
  min-height: 40px;
  border: 1px solid var(--bb-border-strong) !important;
  background: var(--bb-surface) !important;
  color: var(--bb-text) !important;
  font-weight: 600 !important;
  font-size: 13px !important;
  box-shadow: var(--bb-shadow-sm) !important;
  transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease, transform 0.15s ease;
}
.stApp [data-testid="stButton"] button p {
  color: inherit !important;
  font-weight: 600 !important;
  font-size: 13px !important;
}
.stApp [data-testid="stButton"] button:hover {
  border-color: var(--bb-primary) !important;
  color: var(--bb-primary) !important;
  background: var(--bb-primary-soft) !important;
}
.stApp [data-testid="stButton"] button:active {
  transform: translateY(1px);
}
.stApp [data-testid="stDownloadButton"] button {
  background: var(--bb-primary-solid) !important;
  color: #FFFFFF !important;
  border: 1px solid transparent !important;
  border-radius: 11px !important;
  min-height: 42px;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  box-shadow: var(--bb-download-shadow) !important;
  transition: background 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.stApp [data-testid="stDownloadButton"] button:hover {
  background: var(--bb-primary-solid-hover) !important;
  color: #FFFFFF !important;
  border-color: transparent !important;
  transform: translateY(-1px);
}
.stApp [data-testid="stDownloadButton"] button p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
}
.stApp [data-testid="stButton"] button:focus-visible,
.stApp [data-testid="stDownloadButton"] button:focus-visible {
  outline: none !important;
  box-shadow: 0 0 0 3px var(--bb-primary-ring) !important;
}

/* ---------- Hero ---------- */
.bb-hero {
  padding: 0 0 12px;
  margin: 0;
}
.bb-overline {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: var(--bb-primary);
  text-transform: uppercase;
  margin-bottom: 7px;
  display: flex;
  align-items: center;
  gap: 6px;
}
.bb-overline-sep {
  color: var(--bb-faint);
  font-weight: 500;
}
main .bb-hero h1.bb-title {
  font-size: clamp(28px, 3vw, 36px);
  line-height: 1.08;
  font-weight: 800;
  letter-spacing: -0.035em;
  color: var(--bb-text);
  margin: 0 0 8px 0 !important;
  padding: 0 !important;
}
main .bb-hero p.bb-subtitle {
  font-size: 14px;
  line-height: 1.55;
  color: var(--bb-muted);
  margin: 0 !important;
  max-width: 74ch;
}

/* ---------- Recommendation card ---------- */
.bb-rec {
  --tone: var(--bb-tone-neutral);
  --tone-text: var(--bb-tone-neutral-text);
  --tone-soft: var(--bb-tone-neutral-soft);
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-top: 3px solid var(--tone);
  border-radius: 18px;
  padding: 21px 24px 22px;
  box-shadow: var(--bb-shadow);
}
.bb-tone-a {
  --tone: var(--bb-tone-a);
  --tone-text: var(--bb-tone-a-text);
  --tone-soft: var(--bb-tone-a-soft);
}
.bb-tone-b {
  --tone: var(--bb-tone-b);
  --tone-text: var(--bb-tone-b-text);
  --tone-soft: var(--bb-tone-b-soft);
}
.bb-tone-collect {
  --tone: var(--bb-tone-collect);
  --tone-text: var(--bb-tone-collect-text);
  --tone-soft: var(--bb-tone-collect-soft);
}
.bb-tone-neutral {
  --tone: var(--bb-tone-neutral);
  --tone-text: var(--bb-tone-neutral-text);
  --tone-soft: var(--bb-tone-neutral-soft);
}
.bb-rec-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.bb-eyebrow {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--tone-text);
}
.bb-status-chip {
  font-size: 11px;
  font-weight: 600;
  color: var(--tone-text);
  background: var(--tone-soft);
  padding: 4px 10px;
  border-radius: 999px;
  white-space: nowrap;
}
.bb-rec-title {
  font-size: clamp(25px, 3vw, 33px);
  line-height: 1.1;
  font-weight: 800;
  letter-spacing: -0.035em;
  color: var(--bb-text);
  margin: 8px 0 9px 0 !important;
  padding: 0 !important;
}
.bb-rec-summary {
  font-size: 14px;
  line-height: 1.6;
  color: var(--bb-text-secondary);
  max-width: 78ch;
  margin: 0 !important;
}
.bb-rec-evidence {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 11px;
  margin-top: 18px;
}
.bb-evidence {
  background: var(--bb-surface-alt);
  border: 1px solid var(--bb-border);
  border-radius: 13px;
  padding: 13px 15px 12px;
}
.bb-evidence-label {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.075em;
  text-transform: uppercase;
  color: var(--bb-muted);
  margin-bottom: 5px;
  line-height: 1.3;
}
.bb-evidence-value {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--bb-text);
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}
.bb-evidence-unit {
  font-size: 12px;
  font-weight: 500;
  color: var(--bb-muted);
  letter-spacing: 0;
  margin-left: 3px;
}
.bb-evidence-note {
  font-size: 11px;
  line-height: 1.45;
  color: var(--bb-muted);
  margin-top: 5px;
}
.bb-rec-details {
  display: grid;
  grid-template-columns: 1.06fr 1fr;
  gap: 26px;
  margin-top: 20px;
  padding-top: 18px;
  border-top: 1px solid var(--bb-border);
}
.bb-detail-title {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.095em;
  text-transform: uppercase;
  color: var(--bb-muted);
  margin: 0 0 9px 0;
}
.bb-detail-list {
  margin: 0;
  padding: 0;
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.bb-detail-list li {
  position: relative;
  padding-left: 15px;
  font-size: 12.5px;
  line-height: 1.58;
  color: var(--bb-text-secondary);
  margin: 0;
}
.bb-detail-list li::before {
  content: "";
  position: absolute;
  left: 0;
  top: 7.5px;
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--tone);
  opacity: 0.9;
}
.bb-detail-uncertainty .bb-detail-list li::before {
  background: var(--bb-muted);
  opacity: 0.65;
}

/* ---------- Metric cards ---------- */
.bb-metric {
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-radius: 16px;
  padding: 15px 16px 14px;
  box-shadow: var(--bb-shadow-sm);
  min-height: 124px;
  display: flex;
  flex-direction: column;
}
.bb-metric-top {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-bottom: 9px;
}
.bb-metric-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--bb-muted);
  flex: 0 0 auto;
}
.bb-metric[data-accent="a"] .bb-metric-dot { background: var(--bb-color-a); }
.bb-metric[data-accent="b"] .bb-metric-dot { background: var(--bb-color-b); }
.bb-metric-label {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--bb-muted);
  line-height: 1.3;
}
.bb-metric-value {
  font-size: clamp(23px, 2.2vw, 30px);
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.15;
  color: var(--bb-text);
  font-variant-numeric: tabular-nums;
  margin-bottom: auto;
}
.bb-metric-note {
  font-size: 11px;
  line-height: 1.45;
  color: var(--bb-muted);
  margin-top: 8px;
}

/* ---------- Charts ---------- */
.bb-section-head {
  margin-top: 6px;
}
.bb-section-title {
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--bb-text);
  line-height: 1.2;
}
.bb-section-sub {
  font-size: 12.5px;
  color: var(--bb-muted);
  margin-top: 3px;
  line-height: 1.5;
}
.bb-chart-head {
  margin: 0 2px;
}
.bb-chart-title {
  font-size: 14px;
  font-weight: 700;
  letter-spacing: -0.012em;
  color: var(--bb-text);
  line-height: 1.3;
}
.bb-chart-sub {
  font-size: 11.5px;
  color: var(--bb-muted);
  line-height: 1.45;
  margin-top: 2px;
}
.stApp [data-testid="stPlotlyChart"] {
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-radius: 18px;
  padding: 0;
  box-shadow: var(--bb-shadow-sm);
  overflow: hidden;
}

/* ---------- Summary card ---------- */
.bb-summary-card {
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-radius: 18px;
  box-shadow: var(--bb-shadow-sm);
  overflow: hidden;
  margin-top: 4px;
}
.bb-summary-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  padding: 17px 20px 13px;
  flex-wrap: wrap;
}
.bb-card-title {
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: var(--bb-text);
  line-height: 1.3;
}
.bb-card-sub {
  font-size: 12px;
  color: var(--bb-muted);
  margin-top: 2px;
  line-height: 1.45;
}
.bb-chip-row {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.bb-small-chip {
  font-size: 10.5px;
  font-weight: 600;
  color: var(--bb-muted);
  background: var(--bb-surface-alt);
  border: 1px solid var(--bb-border);
  border-radius: 999px;
  padding: 4px 9px;
  white-space: nowrap;
}
.bb-table-scroll {
  overflow-x: auto;
}
table.bb-table {
  width: 100%;
  border-collapse: collapse;
  min-width: 620px;
  font-size: 13px;
}
table.bb-table th {
  text-align: left;
  padding: 9px 20px;
  background: var(--bb-surface-alt);
  border-top: 1px solid var(--bb-border);
  border-bottom: 1px solid var(--bb-border);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--bb-muted);
  white-space: nowrap;
}
table.bb-table td {
  padding: 10px 20px;
  border-bottom: 1px solid var(--bb-border);
  color: var(--bb-text-secondary);
  vertical-align: middle;
  line-height: 1.4;
}
table.bb-table tr:last-child td {
  border-bottom: 0;
}
table.bb-table td.bb-row-label {
  color: var(--bb-muted);
  font-weight: 500;
  width: 34%;
  white-space: nowrap;
  font-size: 12.5px;
}
table.bb-table td.bb-val {
  color: var(--bb-text);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  width: 33%;
}
.bb-th-dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  margin-right: 6px;
  vertical-align: 1px;
}
.bb-cell-sub {
  color: var(--bb-muted);
  font-weight: 500;
  margin-left: 5px;
  font-size: 11.5px;
}
.bb-diff-strip {
  padding: 13px 20px 15px;
  background: var(--bb-surface-alt);
  border-top: 1px solid var(--bb-border);
}
.bb-diff-head {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 9px;
  flex-wrap: wrap;
}
.bb-diff-title {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--bb-muted);
}
.bb-diff-tag {
  font-size: 10px;
  font-weight: 600;
  color: var(--bb-muted);
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-radius: 999px;
  padding: 1px 7px;
}
.bb-diff-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}
.bb-diff-item span {
  display: block;
  font-size: 10.5px;
  color: var(--bb-muted);
  font-weight: 500;
  margin-bottom: 2px;
}
.bb-diff-item strong {
  display: block;
  font-size: 14px;
  font-weight: 600;
  color: var(--bb-text);
  letter-spacing: -0.01em;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

/* ---------- Footnote & errors ---------- */
.bb-footnote {
  font-size: 11.5px;
  line-height: 1.62;
  color: var(--bb-muted);
  border-top: 1px solid var(--bb-border);
  padding-top: 13px;
  margin-top: 2px;
}
.bb-footnote strong {
  color: var(--bb-text-secondary);
  font-weight: 600;
}
.bb-error-card {
  display: flex;
  gap: 14px;
  background: var(--bb-danger-bg);
  border: 1px solid var(--bb-danger-border);
  border-radius: 16px;
  padding: 19px 21px;
  margin-top: 4px;
}
.bb-error-icon {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: var(--bb-danger-border);
  color: var(--bb-danger-text);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 15px;
  flex: 0 0 auto;
}
.bb-error-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--bb-danger-text);
  margin-bottom: 3px;
}
.bb-error-sub {
  font-size: 12.5px;
  color: var(--bb-danger-text);
  margin: 0 0 8px 0 !important;
  line-height: 1.5;
}
.bb-error-list {
  margin: 0;
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.bb-error-list li {
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--bb-danger-text);
}
.bb-error-help {
  font-size: 12px;
  color: var(--bb-text-secondary);
  margin-top: 12px;
  line-height: 1.55;
}

/* ---------- V2: readouts, diagnostics, sensitivity, robustness ---------- */
.bb-side-readout {
  font-size: 10.5px;
  line-height: 1.4;
  color: var(--bb-muted);
  margin: -1px 0 3px;
}
.bb-side-readout b {
  color: var(--bb-text-secondary);
  font-weight: 600;
}
.bb-side-readout-muted {
  color: var(--bb-faint);
}
.stApp [data-testid="stCheckbox"] {
  margin: -2px 0;
}
.stApp [data-testid="stCheckbox"] p {
  font-size: 12px !important;
  font-weight: 600 !important;
  color: var(--bb-text-secondary) !important;
}
.bb-metric-value.bb-compact {
  font-size: clamp(18px, 1.75vw, 24px);
  letter-spacing: -0.025em;
  white-space: nowrap;
}

.bb-diag-card {
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-radius: 18px;
  box-shadow: var(--bb-shadow-sm);
  padding: 18px 20px 16px;
  margin-top: 4px;
}
.bb-diag-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.bb-diag-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  gap: 9px;
  margin-top: 14px;
}
.bb-diag-item {
  background: var(--bb-surface-alt);
  border: 1px solid var(--bb-border);
  border-radius: 11px;
  padding: 10px 12px;
}
.bb-diag-label {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.055em;
  text-transform: uppercase;
  color: var(--bb-muted);
  line-height: 1.3;
}
.bb-diag-value {
  font-size: 16px;
  font-weight: 700;
  color: var(--bb-text);
  font-variant-numeric: tabular-nums;
  margin-top: 3px;
}
.bb-diag-check {
  margin-top: 13px;
  padding: 11px 13px;
  background: var(--bb-primary-soft);
  border: 1px solid var(--bb-border);
  border-radius: 11px;
  font-size: 12px;
  line-height: 1.55;
  color: var(--bb-text-secondary);
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.bb-diag-check b {
  color: var(--bb-text);
  font-size: 11px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.bb-diag-note {
  margin-top: 10px;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--bb-muted);
}

.bb-sens-card {
  --sens-color: var(--bb-tone-neutral);
  --sens-text: var(--bb-tone-neutral-text);
  --sens-soft: var(--bb-tone-neutral-soft);
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-left: 3px solid var(--sens-color);
  border-radius: 16px;
  padding: 17px 20px 15px;
  box-shadow: var(--bb-shadow-sm);
  margin-top: 4px;
}
.bb-sens-robust {
  --sens-color: var(--bb-tone-b);
  --sens-text: var(--bb-tone-b-text);
  --sens-soft: var(--bb-tone-b-soft);
}
.bb-sens-somewhat {
  --sens-color: var(--bb-tone-collect);
  --sens-text: var(--bb-tone-collect-text);
  --sens-soft: var(--bb-tone-collect-soft);
}
.bb-sens-high {
  --sens-color: var(--bb-danger-text);
  --sens-text: var(--bb-danger-text);
  --sens-soft: var(--bb-danger-bg);
}
.bb-sens-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.bb-sens-title {
  font-size: 20px;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: var(--sens-text);
  margin-top: 3px;
}
.bb-sens-explanation {
  font-size: 13px;
  line-height: 1.6;
  color: var(--bb-text-secondary);
  margin: 10px 0 0;
}
.bb-sens-criteria {
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--bb-muted);
  margin-top: 9px;
}
.bb-sens-criteria b {
  color: var(--bb-text-secondary);
}
.bb-sens-duplicate {
  font-size: 11.5px;
  line-height: 1.5;
  color: var(--bb-muted);
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--bb-border);
}
.bb-scenario-table {
  min-width: 900px;
}
.bb-scenario-table td {
  vertical-align: top;
}
.bb-scenario-table td.bb-num {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  font-weight: 600;
  color: var(--bb-text);
}
.bb-scenario-table .bb-prior-cell {
  min-width: 190px;
}
.bb-mobile-hint {
  display: none;
  margin-top: 6px;
  font-size: 11px;
  color: var(--bb-muted);
}
.st-key-bb_chart_robustness {
  overflow-x: auto;
  margin-left: auto;
  margin-right: auto;
}
.st-key-bb_chart_robustness [data-testid="stPlotlyChart"] {
  margin-left: auto;
  margin-right: auto;
}
.bb-prior-name {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--bb-text);
  line-height: 1.35;
}
.bb-main-row td {
  background: var(--bb-primary-soft);
}
.bb-main-badge {
  display: inline-block;
  margin-top: 5px;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--bb-primary);
  background: var(--bb-primary-soft);
  border: 1px solid var(--bb-border);
  border-radius: 999px;
  padding: 2px 7px;
}
.bb-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 10.5px;
  font-weight: 600;
  line-height: 1.3;
  border-radius: 999px;
  padding: 4px 9px;
  white-space: nowrap;
}
.bb-pill-a {
  color: var(--bb-tone-a-text);
  background: var(--bb-tone-a-soft);
}
.bb-pill-b {
  color: var(--bb-tone-b-text);
  background: var(--bb-tone-b-soft);
}
.bb-pill-collect {
  color: var(--bb-tone-collect-text);
  background: var(--bb-tone-collect-soft);
}
.bb-pill-neutral {
  color: var(--bb-tone-neutral-text);
  background: var(--bb-tone-neutral-soft);
}

.bb-robust-card {
  background: var(--bb-surface);
  border: 1px solid var(--bb-border);
  border-radius: 18px;
  box-shadow: var(--bb-shadow-sm);
  padding: 18px 20px 16px;
  margin-top: 4px;
}
.bb-robust-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.bb-robust-explanation {
  font-size: 13px;
  line-height: 1.6;
  color: var(--bb-text-secondary);
  margin: 10px 0 0;
}
.bb-robust-current {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 12px;
  padding: 10px 12px;
  background: var(--bb-surface-alt);
  border: 1px solid var(--bb-border);
  border-radius: 11px;
  font-size: 12px;
  color: var(--bb-text-secondary);
}
.bb-robust-current b {
  color: var(--bb-text);
}
.bb-robust-note {
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--bb-muted);
  margin-top: 10px;
}
.bb-legend-row {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 11px;
}
.bb-legend-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 10.5px;
  font-weight: 600;
  color: var(--bb-text-secondary);
  background: var(--bb-surface-alt);
  border: 1px solid var(--bb-border);
  border-radius: 999px;
  padding: 4px 9px;
}
.bb-legend-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--bb-muted);
}
.bb-pill-a .bb-legend-dot { background: var(--bb-tone-a); }
.bb-pill-b .bb-legend-dot { background: var(--bb-tone-b); }
.bb-pill-collect .bb-legend-dot { background: var(--bb-tone-collect); }
.bb-pill-neutral .bb-legend-dot { background: var(--bb-tone-neutral); }

.stApp .st-key-bb_download_markdown [data-testid="stDownloadButton"] button {
  background: var(--bb-surface) !important;
  color: var(--bb-text) !important;
  border: 1px solid var(--bb-border-strong) !important;
  box-shadow: var(--bb-shadow-sm) !important;
}
.stApp .st-key-bb_download_markdown [data-testid="stDownloadButton"] button p {
  color: var(--bb-text) !important;
}
.stApp .st-key-bb_download_markdown [data-testid="stDownloadButton"] button:hover {
  background: var(--bb-primary-soft) !important;
  color: var(--bb-primary) !important;
  border-color: var(--bb-primary) !important;
}
.stApp .st-key-bb_download_markdown [data-testid="stDownloadButton"] button:hover p {
  color: var(--bb-primary) !important;
}

/* Contain wide exported tables without widening the whole mobile page. */
main [data-testid="stMarkdownContainer"] > table {
  display: block;
  max-width: 100%;
  overflow-x: auto;
  overscroll-behavior-inline: contain;
}
main [data-testid="stMarkdownContainer"] > table :is(th, td) {
  min-width: 7rem;
}
main :is(h1,h2,h3) {
  overflow-wrap: anywhere;
}
main :is(.xtick, .ytick, .g-xtitle, .g-ytitle) text,
main .legendtext {
  fill: var(--bb-text-secondary) !important;
}
/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"] {
    padding: 3rem 1.15rem 3rem !important;
  }
  .bb-rec {
    padding: 19px 17px 20px;
  }
  .bb-rec-details {
    grid-template-columns: 1fr;
    gap: 17px;
  }
  .bb-diff-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .bb-title {
    font-size: 28px;
  }
  .bb-sens-title {
    font-size: 18px;
  }
  .bb-scenario-table {
    min-width: 860px;
  }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] {
    padding: 2.8rem 0.85rem 2.5rem !important;
  }
  main h1, main .bb-hero h1.bb-title {
    font-size: 1.65rem !important;
    line-height: 1.18 !important;
    letter-spacing: -.03em;
  }
  main h2 {font-size: 1.4rem !important;}
  main h3 {font-size: 1.2rem !important;}
  main [data-testid="stMetricValue"] {font-size: 1.65rem;}
  main [data-testid="stDownloadButton"] button {width: 100%;}
  main [data-testid="stDownloadButton"] {width: 100%;}
  main .bb-rec {margin-top: 10px;}
  .bb-rec {
    border-radius: 16px;
    padding: 17px 15px 18px;
  }
  .bb-rec-head {
    flex-wrap: wrap;
    gap: 6px;
  }
  .bb-summary-head {
    flex-direction: column;
    padding: 15px 15px 12px;
  }
  .bb-diff-strip {
    padding: 12px 15px 14px;
  }
  table.bb-table {
    min-width: 0;
    font-size: 11.5px;
  }
  table.bb-table th, table.bb-table td {
    padding: 8px 9px;
  }
  table.bb-table td.bb-row-label {
    width: 31%;
    white-space: normal;
    font-size: 11px;
  }
  table.bb-table td.bb-val {
    width: 34.5%;
    white-space: normal;
    font-size: 11.5px;
  }
  table.bb-table th {
    font-size: 9.5px;
    letter-spacing: 0.05em;
  }
  .bb-cell-sub {
    display: block;
    margin-left: 0;
    font-size: 10.5px;
  }
  .bb-metric {
    min-height: 106px;
  }
  .bb-metric-value.bb-compact {
    font-size: 18px;
  }
  .bb-diag-card,
  .bb-sens-card,
  .bb-robust-card {
    padding: 15px 14px;
    border-radius: 15px;
  }
  .bb-diag-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .bb-robust-current {
    align-items: flex-start;
    flex-direction: column;
  }
  .bb-sens-title {
    font-size: 17px;
  }
  .bb-scenario-table {
    min-width: 760px;
  }
  .bb-mobile-hint {
    display: block;
  }
}
</style>
"""


def _inject_styles(theme: str) -> None:
    tokens = _UI_TOKENS["dark" if theme == "dark" else "light"]
    css = _CSS_TEMPLATE
    # Streamlit can report the previous theme during initial load or a switch.
    # Resolve color tokens in the browser using the app's current color-scheme.
    for key, value in tokens.items():
        if "SHADOW" not in key:
            value = f"light-dark({_UI_TOKENS['light'][key]}, {_UI_TOKENS['dark'][key]})"
        css = css.replace(f"__{key}__", value)
    st.markdown(css, unsafe_allow_html=True)


def _active_theme() -> str:
    try:
        theme_type = getattr(st.context.theme, "type", None)
        if theme_type in ("light", "dark"):
            return theme_type
    except Exception:
        pass
    try:
        base = st.get_option("theme.base")
        if base in ("light", "dark"):
            return base
    except Exception:
        pass
    return "light"


# --- Formatting helpers --------------------------------------------------------


def _e(value: Any) -> str:
    return html.escape(str(value))


def _fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def _pp_parts(value: float) -> str:
    """Format a proportion as percentage points, keeping tiny values visible."""

    points = value * 100.0
    if abs(points) < 5e-9:
        points = 0.0
    if points == 0.0:
        return "0.00"
    if abs(points) < 0.0001:
        return f"{points:.2e}"
    if abs(points) < 0.01:
        return f"{points:.4f}"
    return f"{points:.2f}"


def _fmt_pp(value: float) -> str:
    return f"{_pp_parts(value)} pp"


def _signed_pp(value: float) -> str:
    points = value * 100.0
    if abs(points) < 5e-9:
        points = 0.0
    if points == 0.0:
        return "+0.00 pp"
    if abs(points) < 0.0001:
        return f"{points:+.2e} pp"
    if abs(points) < 0.01:
        return f"{points:+.4f} pp"
    return f"{points:+.2f} pp"


def _fmt_interval(lower: float, upper: float) -> str:
    def signed(point_value: float) -> str:
        points = point_value * 100.0
        if abs(points) < 5e-9:
            points = 0.0
        if abs(points) < 0.0001 and points != 0.0:
            return f"{points:+.2e}"
        if abs(points) < 0.01 and points != 0.0:
            return f"{points:+.4f}"
        return f"{points:+.2f}"

    return f"[{signed(lower)}, {signed(upper)}] pp"


def _fmt_param(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def _fmt_se_pp(value: float) -> str:
    """Format a Monte Carlo standard error in percentage points."""

    points = float(value) * 100.0
    if abs(points) < 5e-9:
        return "0.000"
    if abs(points) < 0.00001:
        return "<0.00001"
    if abs(points) < 0.001:
        return f"{points:.5f}"
    if abs(points) < 0.1:
        return f"{points:.3f}"
    return f"{points:.2f}"


def _variant_readout_html(visitors: Any, conversions: Any) -> str:
    """Show the observed rate immediately below a variant's inputs."""

    try:
        if (
            isinstance(visitors, Real)
            and not isinstance(visitors, bool)
            and isinstance(conversions, Real)
            and not isinstance(conversions, bool)
            and math.isfinite(float(visitors))
            and math.isfinite(float(conversions))
            and float(visitors).is_integer()
            and float(conversions).is_integer()
            and 1 <= int(visitors) <= 1_000_000_000
            and 0 <= int(conversions) <= int(visitors)
        ):
            rate = int(conversions) / int(visitors)
            return (
                '<div class="bb-side-readout">Observed rate '
                f"<b>{_fmt_pct(rate)}</b> · {int(conversions):,} / {int(visitors):,}</div>"
            )
    except (TypeError, ValueError, OverflowError):
        pass
    return (
        '<div class="bb-side-readout bb-side-readout-muted">'
        "Enter valid counts to see the observed rate.</div>"
    )


def _prior_caption_html(alpha: Any, beta: Any) -> str:
    """Describe the shared prior and its concentration when inputs are valid."""

    try:
        alpha_value = float(alpha)
        beta_value = float(beta)
        if (
            math.isfinite(alpha_value)
            and math.isfinite(beta_value)
            and MIN_PRIOR_PARAMETER <= alpha_value <= MAX_PRIOR_PARAMETER
            and MIN_PRIOR_PARAMETER <= beta_value <= MAX_PRIOR_PARAMETER
        ):
            uniform = (
                " · uniform"
                if abs(alpha_value - 1.0) < 1e-12 and abs(beta_value - 1.0) < 1e-12
                else ""
            )
            return (
                '<div class="bb-side-caption">Shared by both variants. '
                f"Prior Beta({_fmt_param(alpha_value)}, {_fmt_param(beta_value)}){uniform} "
                f"· α+β = {_fmt_param(alpha_value + beta_value)} pseudo-observations.</div>"
            )
    except (TypeError, ValueError, OverflowError):
        pass
    return (
        '<div class="bb-side-caption">Shared by both variants. '
        "Check prior parameters above.</div>"
    )


# --- Static HTML fragments -----------------------------------------------------


_LOGO_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M3 18.5C5.3 18.5 6.6 7.5 9.7 7.5C12.8 7.5 13.7 16 16.5 16'
    'C18.3 16 19.5 12.5 21 12.5" stroke="white" stroke-width="2.1" '
    'stroke-linecap="round"/>'
    '<circle cx="9.7" cy="7.5" r="1.9" fill="white"/>'
    '<path d="M4 20.5H20" stroke="white" stroke-width="1.8" '
    'stroke-linecap="round" opacity=".55"/>'
    "</svg>"
)


def _sidebar_brand_html() -> str:
    return dedent(
        f"""
        <div class="bb-side-brand">
          <div class="bb-brand-mark">{_LOGO_SVG}</div>
          <div>
            <div class="bb-brand-name">BayesBench</div>
            <div class="bb-brand-sub">Bayesian experimentation</div>
          </div>
        </div>
        """
    ).strip()


def _side_heading_html(title: str, dot: str | None = None, meta: str | None = None) -> str:
    dot_html = f'<span class="bb-dot bb-dot-{dot}"></span>' if dot else ""
    meta_html = f'<span class="bb-side-meta">{_e(meta)}</span>' if meta else ""
    return (
        f'<div class="bb-side-heading">{dot_html}<span>{_e(title)}</span>'
        f"{meta_html}</div>"
    )


def _hero_html(subtitle: str) -> str:
    return dedent(
        f"""
        <div class="bb-hero">
          <div class="bb-overline">BayesBench <span class="bb-overline-sep">/</span> Decision dashboard</div>
          <h1 class="bb-title">Experiment overview</h1>
          <p class="bb-subtitle">{_e(subtitle)}</p>
        </div>
        """
    ).strip()


def _section_head_html(title: str, subtitle: str) -> str:
    return dedent(
        f"""
        <div class="bb-section-head">
          <div class="bb-section-title">{_e(title)}</div>
          <div class="bb-section-sub">{_e(subtitle)}</div>
        </div>
        """
    ).strip()


def _chart_head_html(title: str, subtitle: str) -> str:
    return dedent(
        f"""
        <div class="bb-chart-head">
          <div class="bb-chart-title">{_e(title)}</div>
          <div class="bb-chart-sub">{_e(subtitle)}</div>
        </div>
        """
    ).strip()


# --- Sidebar and session state -------------------------------------------------


def _init_state() -> None:
    for key, value in WIDGET_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_lab() -> None:
    for key in list(st.session_state):
        if key.startswith("lab_") or key in ("_plan", "_joint", "_history"):
            del st.session_state[key]


def _load_example() -> None:
    _reset_lab()
    for key, value in WIDGET_DEFAULTS.items():
        st.session_state[key] = value


def _reset_inputs() -> None:
    _reset_lab()

    for key, value in WIDGET_DEFAULTS.items():
        st.session_state[key] = value


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:

        st.markdown('<div class="bb-side-divider"></div>', unsafe_allow_html=True)

        st.markdown(_side_heading_html("Variant A", "a"), unsafe_allow_html=True)
        col_a1, col_a2 = st.columns(2, gap="small")
        with col_a1:
            visitors_a = st.number_input(
                "Visitors",
                key="bb_visitors_a",
                step=1,
                format="%d",
                help="Total visitors exposed to Variant A. Must be a whole number of at least 1.",
            )
        with col_a2:
            conversions_a = st.number_input(
                "Conversions",
                key="bb_conversions_a",
                step=1,
                format="%d",
                help="Variant A visitors who converted. Cannot be negative or exceed visitors.",
            )
        st.markdown(
            _variant_readout_html(visitors_a, conversions_a),
            unsafe_allow_html=True,
        )

        st.markdown(_side_heading_html("Variant B", "b"), unsafe_allow_html=True)
        col_b1, col_b2 = st.columns(2, gap="small")
        with col_b1:
            visitors_b = st.number_input(
                "Visitors",
                key="bb_visitors_b",
                step=1,
                format="%d",
                help="Total visitors exposed to Variant B. Must be a whole number of at least 1.",
            )
        with col_b2:
            conversions_b = st.number_input(
                "Conversions",
                key="bb_conversions_b",
                step=1,
                format="%d",
                help="Variant B visitors who converted. Cannot be negative or exceed visitors.",
            )
        st.markdown(
            _variant_readout_html(visitors_b, conversions_b),
            unsafe_allow_html=True,
        )

        st.markdown('<div class="bb-side-divider"></div>', unsafe_allow_html=True)

        st.markdown(
            _side_heading_html("Prior distribution", meta="Beta(α, β)"),
            unsafe_allow_html=True,
        )
        mode = st.selectbox("Prior settings", ["Custom Beta", "Uniform", "Jeffreys", "Weak symmetric", "Mean and effective count"], key="lab_ab_prior")
        if mode == "Mean and effective count":
            m = st.number_input("Prior mean", .001, .999, .1, format="%.3f", key="lab_ab_mean")
            strength = st.number_input("Effective count", .1, 1e6, 10., key="lab_ab_strength")
            p = prior_from_mean(m, strength)
            st.session_state.bb_prior_alpha = p.alpha
            st.session_state.bb_prior_beta = p.beta
        elif mode != "Custom Beta":
            x = {"Uniform": 1., "Jeffreys": .5, "Weak symmetric": 2.}[mode]
            st.session_state.bb_prior_alpha = x
            st.session_state.bb_prior_beta = x
        col_p1, col_p2 = st.columns(2, gap="small")
        with col_p1:
            prior_alpha = st.number_input(
                "Alpha (α)",
                key="bb_prior_alpha", disabled=mode != "Custom Beta",
                step=0.1,
                format="%.2f",
                help=(
                    "First shape parameter of the shared Beta prior. Must be between "
                    f"{MIN_PRIOR_PARAMETER:g} and {MAX_PRIOR_PARAMETER:,.0f}. "
                    "Default 1.0 gives a uniform prior with Beta(1, 1)."
                ),
            )
        with col_p2:
            prior_beta = st.number_input(
                "Beta (β)",
                key="bb_prior_beta", disabled=mode != "Custom Beta",
                step=0.1,
                format="%.2f",
                help=(
                    "Second shape parameter of the shared Beta prior. Must be between "
                    f"{MIN_PRIOR_PARAMETER:g} and {MAX_PRIOR_PARAMETER:,.0f}. "
                    "Default 1.0 gives a uniform prior with Beta(1, 1)."
                ),
            )
        st.markdown(
            _prior_caption_html(prior_alpha, prior_beta),
            unsafe_allow_html=True,
        )

        st.markdown('<div class="bb-side-divider"></div>', unsafe_allow_html=True)

        st.markdown(_side_heading_html("Decision rules"), unsafe_allow_html=True)
        col_d1, col_d2 = st.columns(2, gap="small")
        with col_d1:
            confidence = st.number_input(
                "Confidence",
                key="bb_confidence",
                step=0.01,
                format="%.2f",
                help=(
                    "Minimum posterior probability of superiority needed to choose a "
                    "variant. Must be greater than 0.50 and less than 1.00."
                ),
            )
        with col_d2:
            rope_pp = st.number_input(
                "Margin (pp)",
                key="bb_rope_pp",
                step=0.1,
                format="%.2f",
                help=(
                    "Practical-equivalence margin in percentage points. Differences "
                    "within ± this margin count as practically equivalent. "
                    "1.0 means ±1 percentage point."
                ),
            )

        with st.expander("Advanced settings"):
            st.markdown(_side_heading_html("Simulation"), unsafe_allow_html=True)
            col_s1, col_s2 = st.columns(2, gap="small")
            with col_s1:
                mc_samples = st.number_input(
                    "Samples / variant",
                    key="bb_mc_samples",
                    step=50_000,
                    format="%d",
                    help=(
                        f"Posterior draws per variant. Must be between {MIN_MC_SAMPLES:,} "
                        f"and {MAX_MC_SAMPLES:,}."
                    ),
                )
            with col_s2:
                seed = st.number_input(
                    "Random seed",
                    key="bb_seed",
                    step=1,
                    format="%d",
                    help="Seed for reproducible Monte Carlo sampling. Use a non-negative whole number.",
                )

            st.markdown('<div class="bb-side-divider"></div>', unsafe_allow_html=True)
            st.markdown(_side_heading_html("Analysis sections"), unsafe_allow_html=True)
            show_sensitivity = st.checkbox(
                "Prior sensitivity",
                key="bb_show_sensitivity",
                help=(
                    "Compare your prior with Uniform Beta(1, 1), Jeffreys "
                    "Beta(0.5, 0.5), and symmetric Beta(2, 2). The main analysis "
                    "still uses your selected prior."
                ),
            )
            show_robustness = st.checkbox(
                "Decision robustness",
                key="bb_show_robustness",
                help=(
                    "Evaluate the recommendation across a grid of confidence "
                    "thresholds and practical-equivalence margins. The statistical "
                    "evidence does not change in this grid."
                ),
            )

            st.markdown('<div class="bb-side-divider"></div>', unsafe_allow_html=True)
        button_left, button_right = st.columns([0.62, 0.38], gap="small")
        with button_left:
            st.button(
                "Load example",
                key="bb_load_example",
                width="stretch",
                icon=":material/restart_alt:",
                on_click=_load_example,
                help="Load the bundled sample experiment and reset all controls.",
            )
        with button_right:
            st.button(
                "Reset",
                key="bb_reset_inputs",
                width="stretch",
                on_click=_reset_inputs,
                help="Reset all inputs and analysis sections to their defaults.",
            )
        st.markdown(
            '<div class="bb-side-caption">Results recalculate automatically when any input changes.</div>',
            unsafe_allow_html=True,
        )

    rope_threshold: Any
    if rope_pp is None:
        rope_threshold = None
    else:
        try:
            rope_threshold = float(rope_pp) / 100.0
        except (TypeError, ValueError):
            rope_threshold = rope_pp

    return {
        "visitors_a": visitors_a,
        "conversions_a": conversions_a,
        "visitors_b": visitors_b,
        "conversions_b": conversions_b,
        "prior_alpha": prior_alpha,
        "prior_beta": prior_beta,
        "mc_samples": mc_samples,
        "confidence_threshold": confidence,
        "rope_threshold": rope_threshold,
        "seed": seed,
        "show_sensitivity": bool(show_sensitivity),
        "show_robustness": bool(show_robustness),
    }


# --- Main content builders -----------------------------------------------------


def _recommendation_html(analysis: BayesianAnalysis, rec: Recommendation) -> str:
    p_a = analysis.probability_a_better
    p_b = analysis.probability_b_better
    p_eq = analysis.probability_equal
    p_rope = analysis.probability_practical_equivalence
    margin = analysis.inputs.rope_threshold
    threshold = analysis.inputs.confidence_threshold

    leader = "B" if p_b >= p_a else "A"
    leader_probability = max(p_a, p_b)
    other_probability = min(p_a, p_b)
    other = "A" if leader == "B" else "B"

    regret_a = analysis.expected_regret_a
    regret_b = analysis.expected_regret_b
    if regret_a <= regret_b:
        regret_variant, lower_regret = "A", regret_a
    else:
        regret_variant, lower_regret = "B", regret_b

    tone_by_action = {
        "choose_a": "a",
        "choose_b": "b",
        "collect_more_data": "collect",
        "no_meaningful_difference": "neutral",
    }
    chip_by_action = {
        "choose_a": "Decision rule met",
        "choose_b": "Decision rule met",
        "collect_more_data": "More evidence needed",
        "no_meaningful_difference": "Practical equivalence",
    }
    tone = tone_by_action[rec.action]

    justification_items = "".join(f"<li>{_e(item)}</li>" for item in rec.justification)
    uncertainty_items = "".join(f"<li>{_e(item)}</li>" for item in rec.uncertainty_notes)
    assumption_items = "".join(f"<li>{_e(item)}</li>" for item in rec.model_assumptions)
    change_items = "".join(f"<li>{_e(item)}</li>" for item in rec.what_could_change)

    if margin > 0:
        equivalence_note = (
            f"P(|pB − pA| ≤ {_fmt_pp(margin)}) · threshold {_fmt_pct(threshold)}"
        )
    else:
        equivalence_note = (
            f"P(pB = pA) with a zero margin · threshold {_fmt_pct(threshold)}"
        )

    return dedent(
        f"""
        <section class="bb-rec bb-tone-{tone}" aria-label="Recommendation">
          <div class="bb-rec-head">
            <div class="bb-eyebrow">Recommended action</div>
            <span class="bb-status-chip">{_e(chip_by_action[rec.action])}</span>
          </div>
          <div class="bb-rec-title">{_e(rec.title)}</div>
          <p class="bb-rec-summary">{_e(rec.summary)}</p>
          <div class="bb-rec-evidence">
            <div class="bb-evidence">
              <div class="bb-evidence-label">Probability of superiority</div>
              <div class="bb-evidence-value">{_fmt_pct(leader_probability)}<span class="bb-evidence-unit">for {leader}</span></div>
              <div class="bb-evidence-note">P({leader} &gt; {other}) {_fmt_pct(leader_probability)} · P({other} &gt; {leader}) {_fmt_pct(other_probability)} · ties {_fmt_pct(p_eq)}</div>
            </div>
            <div class="bb-evidence">
              <div class="bb-evidence-label">Expected regret</div>
              <div class="bb-evidence-value">{_fmt_pp(lower_regret)}<span class="bb-evidence-unit">if choosing {regret_variant}</span></div>
              <div class="bb-evidence-note">Choose A: {_fmt_pp(regret_a)} · Choose B: {_fmt_pp(regret_b)} · lower is better</div>
            </div>
            <div class="bb-evidence">
              <div class="bb-evidence-label">Practical equivalence</div>
              <div class="bb-evidence-value">{_fmt_pct(p_rope)}</div>
              <div class="bb-evidence-note">{_e(equivalence_note)}</div>
            </div>
          </div>
          <div class="bb-rec-details">
            <div class="bb-detail">
              <div class="bb-detail-title">Statistical justification</div>
              <ul class="bb-detail-list">{justification_items}</ul>
            </div>
            <div class="bb-detail bb-detail-uncertainty">
              <div class="bb-detail-title">Uncertainty considerations</div>
              <ul class="bb-detail-list">{uncertainty_items}</ul>
            </div>
            <div class="bb-detail">
              <div class="bb-detail-title">Model assumptions</div>
              <ul class="bb-detail-list">{assumption_items}</ul>
            </div>
            <div class="bb-detail bb-detail-uncertainty">
              <div class="bb-detail-title">What could change this conclusion</div>
              <ul class="bb-detail-list">{change_items}</ul>
            </div>
          </div>
        </section>
        """
    ).strip()


def _metric_card_html(
    label: str,
    value: str,
    note: str,
    accent: str,
    *,
    compact: bool = False,
) -> str:
    value_class = "bb-metric-value bb-compact" if compact else "bb-metric-value"
    return dedent(
        f"""
        <div class="bb-metric" data-accent="{accent}">
          <div class="bb-metric-top"><span class="bb-metric-dot"></span><span class="bb-metric-label">{_e(label)}</span></div>
          <div class="{value_class}">{_e(value)}</div>
          <div class="bb-metric-note">{_e(note)}</div>
        </div>
        """
    ).strip()


def _render_metric_cards(analysis: BayesianAnalysis) -> None:
    a = analysis.variant_a
    b = analysis.variant_b
    diagnostics = analysis.diagnostics
    se_b = diagnostics.se_probability_b_better if diagnostics else 0.0
    se_a = diagnostics.se_probability_a_better if diagnostics else 0.0
    se_rope = diagnostics.se_probability_practical_equivalence if diagnostics else 0.0
    se_equal = diagnostics.se_probability_equal if diagnostics else 0.0
    se_regret_a = diagnostics.se_expected_regret_a if diagnostics else 0.0
    se_regret_b = diagnostics.se_expected_regret_b if diagnostics else 0.0
    margin = analysis.inputs.rope_threshold

    cards = [
        _metric_card_html(
            "Variant A · observed rate",
            _fmt_pct(a.observed_rate),
            f"{a.conversions:,} conversions / {a.visitors:,} visitors",
            "a",
        ),
        _metric_card_html(
            "Variant B · observed rate",
            _fmt_pct(b.observed_rate),
            f"{b.conversions:,} conversions / {b.visitors:,} visitors",
            "b",
        ),
        _metric_card_html(
            "Variant A · posterior mean",
            _fmt_pct(a.posterior_mean),
            "Includes the prior · exact Beta mean",
            "a",
        ),
        _metric_card_html(
            "Variant B · posterior mean",
            _fmt_pct(b.posterior_mean),
            "Includes the prior · exact Beta mean",
            "b",
        ),
        _metric_card_html(
            "Variant A · 95% credible interval",
            f"{_fmt_pct(a.credible_lower)} – {_fmt_pct(a.credible_upper)}",
            "Equal-tailed · exact Beta quantiles",
            "a",
            compact=True,
        ),
        _metric_card_html(
            "Variant B · 95% credible interval",
            f"{_fmt_pct(b.credible_lower)} – {_fmt_pct(b.credible_upper)}",
            "Equal-tailed · exact Beta quantiles",
            "b",
            compact=True,
        ),
        _metric_card_html(
            "Probability B is better",
            _fmt_pct(analysis.probability_b_better),
            f"P(pB > pA) · MCSE ±{_fmt_se_pp(se_b)} pp",
            "b",
        ),
        _metric_card_html(
            "Probability A is better",
            _fmt_pct(analysis.probability_a_better),
            f"P(pA > pB) · MCSE ±{_fmt_se_pp(se_a)} pp",
            "a",
        ),
        _metric_card_html(
            "Practical equivalence",
            _fmt_pct(analysis.probability_practical_equivalence),
            f"P(|pB − pA| ≤ {_fmt_pp(margin)}) · MCSE ±{_fmt_se_pp(se_rope)} pp",
            "neutral",
        ),
        _metric_card_html(
            "Expected regret · Choose A",
            _fmt_pp(analysis.expected_regret_a),
            f"E[max(pB − pA, 0)] · MCSE ±{_fmt_se_pp(se_regret_a)} pp",
            "neutral",
        ),
        _metric_card_html(
            "Expected regret · Choose B",
            _fmt_pp(analysis.expected_regret_b),
            f"E[max(pA − pB, 0)] · MCSE ±{_fmt_se_pp(se_regret_b)} pp",
            "neutral",
        ),
        _metric_card_html(
            "Probability of exact tie",
            _fmt_pct(analysis.probability_equal),
            f"P(pB = pA) in draws · MCSE ±{_fmt_se_pp(se_equal)} pp",
            "neutral",
        ),
    ]

    for start in (0, 4, 8):
        rows = st.columns(4, gap="small")
        for column, card in zip(rows, cards[start : start + 4]):
            with column:
                st.markdown(card, unsafe_allow_html=True)


def _render_charts(analysis: BayesianAnalysis, theme: str) -> None:
    mc = analysis.inputs.mc_samples
    margin = analysis.inputs.rope_threshold

    st.markdown(
        _section_head_html(
            "Posterior analysis",
            "Three views of the fitted model: posterior densities, the distribution of the difference, and interval uncertainty.",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        _chart_head_html(
            "Posterior distribution comparison",
            ("Cumulative probabilities are shown because a density diverges at a boundary."
             if min(analysis.variant_a.posterior_alpha, analysis.variant_a.posterior_beta,
                    analysis.variant_b.posterior_alpha, analysis.variant_b.posterior_beta) < 1 else
             "Analytical Beta posterior densities for Variant A and Variant B. Dotted markers show posterior means."),
        ),
        unsafe_allow_html=True,
    )
    posterior_fig = posterior_distribution_chart(analysis, theme=theme)
    st.plotly_chart(
        posterior_fig,
        theme=None,
        width="stretch",
        config=CHART_CONFIG,
        key="bb_chart_posterior",
    )

    left, right = st.columns([1.12, 1.0], gap="medium")
    with left:
        if margin > 0:
            difference_subtitle = (
                f"Distribution of pB − pA from {mc:,} paired Monte Carlo draws. "
                f"Shaded band = practical equivalence (±{_fmt_pp(margin)}); "
                "the solid line marks zero."
            )
        else:
            difference_subtitle = (
                f"Distribution of pB − pA from {mc:,} paired Monte Carlo draws. "
                "The solid line marks zero; with a 0.00 pp margin, only exact equality counts as equivalent."
            )
        st.markdown(
            _chart_head_html("Posterior difference distribution", difference_subtitle),
            unsafe_allow_html=True,
        )
        difference_fig = difference_distribution_chart(analysis, theme=theme)
        st.plotly_chart(
            difference_fig,
            theme=None,
            width="stretch",
            config=CHART_CONFIG,
            key="bb_chart_difference",
        )

    with right:
        st.markdown(
            _chart_head_html(
                "Credible interval comparison",
                "95% credible intervals and posterior means (dots) compared with observed conversion rates (diamonds).",
            ),
            unsafe_allow_html=True,
        )
        interval_fig = credible_interval_chart(analysis, theme=theme)
        st.plotly_chart(
            interval_fig,
            theme=None,
            width="stretch",
            config=CHART_CONFIG,
            key="bb_chart_intervals",
        )


def _summary_html(analysis: BayesianAnalysis, theme: str) -> str:
    a = analysis.variant_a
    b = analysis.variant_b
    inputs = analysis.inputs
    tokens = _UI_TOKENS["dark" if theme == "dark" else "light"]

    def variant_cell(dot_color: str, value: str) -> str:
        return (
            f'<td class="bb-val"><span class="bb-th-dot" style="background:{dot_color}"></span>'
            f"{value}</td>"
        )

    dot_a = tokens["COLOR_A"]
    dot_b = tokens["COLOR_B"]

    rows_html = [
        (
            "Observed conversion rate",
            f"{_fmt_pct(a.observed_rate)}"
            f'<span class="bb-cell-sub">({a.conversions:,} / {a.visitors:,})</span>',
            f"{_fmt_pct(b.observed_rate)}"
            f'<span class="bb-cell-sub">({b.conversions:,} / {b.visitors:,})</span>',
        ),
        (
            "Posterior distribution",
            f"Beta({_fmt_param(a.posterior_alpha)}, {_fmt_param(a.posterior_beta)})",
            f"Beta({_fmt_param(b.posterior_alpha)}, {_fmt_param(b.posterior_beta)})",
        ),
        ("Posterior mean", _fmt_pct(a.posterior_mean), _fmt_pct(b.posterior_mean)),
        ("Posterior median", _fmt_pct(a.posterior_median), _fmt_pct(b.posterior_median)),
        (
            "Posterior standard deviation",
            _fmt_pp(a.posterior_sd),
            _fmt_pp(b.posterior_sd),
        ),
        (
            "95% credible interval",
            f"{_fmt_pct(a.credible_lower)} – {_fmt_pct(a.credible_upper)}",
            f"{_fmt_pct(b.credible_lower)} – {_fmt_pct(b.credible_upper)}",
        ),
    ]

    table_rows = ""
    for label, value_a, value_b in rows_html:
        table_rows += (
            f'<tr><td class="bb-row-label">{_e(label)}</td>'
            f"{variant_cell(dot_a, value_a)}"
            f"{variant_cell(dot_b, value_b)}</tr>"
        )

    difference = analysis.difference
    prior_chip = (
        f"Prior Beta({_fmt_param(inputs.prior_alpha)}, {_fmt_param(inputs.prior_beta)})"
    )

    return dedent(
        f"""
        <section class="bb-summary-card" aria-label="Model summary">
          <div class="bb-summary-head">
            <div>
              <div class="bb-card-title">Model summary</div>
              <div class="bb-card-sub">Exact Beta posterior statistics for each variant and Monte Carlo estimates for the difference.</div>
            </div>
            <div class="bb-chip-row">
              <span class="bb-small-chip">{_e(prior_chip)}</span>
              <span class="bb-small-chip">95% equal-tailed intervals</span>
            </div>
          </div>
          <div class="bb-table-scroll">
            <table class="bb-table">
              <thead>
                <tr>
                  <th scope="col">Metric</th>
                  <th scope="col"><span class="bb-th-dot" style="background:{dot_a}"></span>Variant A</th>
                  <th scope="col"><span class="bb-th-dot" style="background:{dot_b}"></span>Variant B</th>
                </tr>
              </thead>
              <tbody>{table_rows}</tbody>
            </table>
          </div>
          <div class="bb-diff-strip">
            <div class="bb-diff-head">
              <span class="bb-diff-title">Posterior difference · B − A</span>
              <span class="bb-diff-tag">Monte Carlo · {inputs.mc_samples:,} draws</span>
            </div>
            <div class="bb-diff-grid">
              <div class="bb-diff-item"><span>Mean</span><strong>{_signed_pp(difference.mean)}</strong></div>
              <div class="bb-diff-item"><span>Median</span><strong>{_signed_pp(difference.median)}</strong></div>
              <div class="bb-diff-item"><span>Standard deviation</span><strong>{_fmt_pp(difference.sd)}</strong></div>
              <div class="bb-diff-item"><span>95% credible interval</span><strong>{_fmt_interval(difference.credible_lower, difference.credible_upper)}</strong></div>
            </div>
          </div>
        </section>
        """
    ).strip()


def _action_legend_html() -> str:
    entries = (
        ("a", "Choose A"),
        ("b", "Choose B"),
        ("collect", "Collect more data"),
        ("neutral", "No meaningful difference established"),
    )
    pills = "".join(
        f'<span class="bb-legend-pill bb-pill-{tone}">'
        f'<span class="bb-legend-dot"></span>{_e(title)}</span>'
        for tone, title in entries
    )
    return f'<div class="bb-legend-row">{pills}</div>'


def _simulation_diagnostics_html(analysis: BayesianAnalysis) -> str:
    diagnostics = analysis.diagnostics
    if diagnostics is None:
        return ""

    numerical = diagnostics.numerical_check
    items = (
        ("P(B &gt; A)", f"±{_fmt_se_pp(diagnostics.se_probability_b_better)} pp"),
        ("P(A &gt; B)", f"±{_fmt_se_pp(diagnostics.se_probability_a_better)} pp"),
        (
            "P(practical equivalence)",
            f"±{_fmt_se_pp(diagnostics.se_probability_practical_equivalence)} pp",
        ),
        (
            "Regret · Choose A",
            f"±{_fmt_se_pp(diagnostics.se_expected_regret_a)} pp",
        ),
        (
            "Regret · Choose B",
            f"±{_fmt_se_pp(diagnostics.se_expected_regret_b)} pp",
        ),
        (
            "Difference mean",
            f"±{_fmt_se_pp(diagnostics.se_difference_mean)} pp",
        ),
    )
    items_html = "".join(
        f'<div class="bb-diag-item"><div class="bb-diag-label">{label}</div>'
        f'<div class="bb-diag-value">{value}</div></div>'
        for label, value in items
    )

    if numerical.reliable and numerical.probability_b_better is not None:
        difference = analysis.probability_b_better - numerical.probability_b_better
        if diagnostics.se_probability_b_better > 0.0:
            z_score = difference / diagnostics.se_probability_b_better
            z_text = f" ({z_score:+.2f} MCSE)"
        else:
            z_text = ""
        check_text = (
            f"SciPy adaptive quadrature gives P(B > A) = "
            f"{_fmt_pct(numerical.probability_b_better, 3)}. The Monte Carlo "
            f"estimate differs by {_signed_pp(difference)}{z_text}. The independent "
            f"complement integral agrees within 1e-5. Estimated absolute error {numerical.estimated_abs_error:.2g}."
        )
    else:
        check_text = (
            "Numerical cross-check unavailable or unreliable for these posterior "
            f"parameters. {numerical.note}"
        )

    return dedent(
        f"""
        <section class="bb-diag-card" aria-label="Monte Carlo diagnostics">
          <div class="bb-diag-head">
            <div>
              <div class="bb-card-title">Monte Carlo diagnostics</div>
              <div class="bb-card-sub">Standard errors for the sample-based estimates. These measure simulation error only.</div>
            </div>
            <span class="bb-small-chip">Simulation error only</span>
          </div>
          <div class="bb-diag-grid">{items_html}</div>
          <div class="bb-diag-check"><b>Independent numerical check</b><span>{_e(check_text)}</span></div>
          <div class="bb-diag-note">Posterior uncertainty is shown by the credible intervals and posterior probabilities. Monte Carlo standard error (MCSE) is numerical approximation error from finite draws; it shrinks as the number of draws increases, but it does not measure or reduce uncertainty about the true conversion rates. Probability MCSE uses the Wald formula sqrt(p̂(1 − p̂) / N), which is 0 when an estimate is exactly 0% or 100%.</div>
        </section>
        """
    ).strip()


def _prior_sensitivity_summary_html(result: PriorSensitivityResult) -> str:
    tone = {
        "robust": "robust",
        "somewhat_sensitive": "somewhat",
        "highly_sensitive": "high",
    }[result.classification]
    duplicate_note = ""
    if result.duplicate_priors_present:
        duplicate_note = (
            '<div class="bb-sens-duplicate">Your selected prior matches one of the '
            "reference priors, so two rows show the same distribution. The "
            "classification counts each distinct prior once.</div>"
        )
    return dedent(
        f"""
        <section class="bb-sens-card bb-sens-{tone}" aria-label="Prior sensitivity summary">
          <div class="bb-sens-head">
            <div>
              <div class="bb-eyebrow">Prior sensitivity</div>
              <div class="bb-sens-title">{_e(result.classification_label)}</div>
            </div>
            <span class="bb-status-chip">{result.unique_prior_count} distinct priors tested</span>
          </div>
          <p class="bb-sens-explanation">{_e(result.explanation)}</p>
          <div class="bb-sens-criteria"><b>Criteria:</b> {_e(result.criteria)}</div>
          {duplicate_note}
        </section>
        """
    ).strip()


def _prior_sensitivity_table_html(result: PriorSensitivityResult) -> str:
    tone_by_action = {
        "choose_a": "a",
        "choose_b": "b",
        "collect_more_data": "collect",
        "no_meaningful_difference": "neutral",
    }
    rows: list[str] = []
    for scenario in result.scenarios:
        analysis = scenario.analysis
        a = analysis.variant_a
        b = analysis.variant_b
        main_badge = (
            '<span class="bb-main-badge">Main analysis</span>'
            if scenario.spec.is_user_prior
            else ""
        )
        prior_cell = (
            f'<div class="bb-prior-name">{_e(scenario.spec.label)}</div>'
            f'<div class="bb-cell-sub">Beta({_fmt_param(scenario.spec.alpha)}, '
            f'{_fmt_param(scenario.spec.beta)})</div>{main_badge}'
        )
        posterior_a = (
            f'<strong>{_fmt_pct(a.posterior_mean)}</strong>'
            f'<div class="bb-cell-sub">95% CI {_fmt_pct(a.credible_lower)} – '
            f'{_fmt_pct(a.credible_upper)}</div>'
            f'<div class="bb-cell-sub">Beta({_fmt_param(a.posterior_alpha)}, '
            f'{_fmt_param(a.posterior_beta)})</div>'
        )
        posterior_b = (
            f'<strong>{_fmt_pct(b.posterior_mean)}</strong>'
            f'<div class="bb-cell-sub">95% CI {_fmt_pct(b.credible_lower)} – '
            f'{_fmt_pct(b.credible_upper)}</div>'
            f'<div class="bb-cell-sub">Beta({_fmt_param(b.posterior_alpha)}, '
            f'{_fmt_param(b.posterior_beta)})</div>'
        )
        probability_pair = (
            f'<strong>{_fmt_pct(analysis.probability_b_better)}</strong>'
            f'<div class="bb-cell-sub">A: {_fmt_pct(analysis.probability_a_better)}</div>'
        )
        regret_pair = (
            f'<strong>{_fmt_pp(analysis.expected_regret_a)}</strong>'
            f'<div class="bb-cell-sub">B: {_fmt_pp(analysis.expected_regret_b)}</div>'
        )
        action_tone = tone_by_action[scenario.recommendation.action]
        decision = (
            f'<span class="bb-pill bb-pill-{action_tone}">'
            f'{_e(scenario.recommendation.title)}</span>'
        )
        row_class = ' class="bb-main-row"' if scenario.spec.is_user_prior else ""
        rows.append(
            f"<tr{row_class}><td class=\"bb-prior-cell\">{prior_cell}</td>"
            f'<td>{posterior_a}</td><td>{posterior_b}</td>'
            f'<td class="bb-num">{probability_pair}</td>'
            f'<td class="bb-num">{_fmt_pct(analysis.probability_practical_equivalence)}</td>'
            f'<td class="bb-num">{regret_pair}</td>'
            f'<td>{decision}</td></tr>'
        )

    return dedent(
        f"""
        <div class="bb-table-scroll">
          <table class="bb-table bb-scenario-table">
            <thead>
              <tr>
                <th scope="col">Prior</th>
                <th scope="col">Variant A posterior</th>
                <th scope="col">Variant B posterior</th>
                <th scope="col">P(B &gt; A) / P(A &gt; B)</th>
                <th scope="col">P(PRACT. EQ.)</th>
                <th scope="col">Regret if A / B</th>
                <th scope="col">Decision</th>
              </tr>
            </thead>
            <tbody>{''.join(rows)}</tbody>
          </table>
        </div>
        <div class="bb-mobile-hint">Scroll horizontally to see all columns.</div>
        """
    ).strip()


def _decision_robustness_summary_html(result: DecisionRobustnessResult) -> str:
    tone_by_action = {
        "choose_a": "a",
        "choose_b": "b",
        "collect_more_data": "collect",
        "no_meaningful_difference": "neutral",
    }
    current_tone = tone_by_action[result.current_action]
    stability = "Stable across tested settings" if result.is_stable else "Mixed across tested settings"
    return dedent(
        f"""
        <section class="bb-robust-card" aria-label="Decision robustness summary">
          <div class="bb-robust-head">
            <div>
              <div class="bb-card-title">Decision robustness</div>
              <div class="bb-card-sub">The statistical evidence is fixed; only the decision-rule settings change.</div>
            </div>
            <span class="bb-small-chip">{stability} · {result.agreement_count}/{result.tested_settings}</span>
          </div>
          <p class="bb-robust-explanation">{_e(result.explanation)}</p>
          <div class="bb-robust-current">
            <span><b>Your current setting:</b> confidence {_fmt_pct(result.current_confidence_threshold)} · margin ±{_fmt_pp(result.current_margin)}</span>
            <span class="bb-pill bb-pill-{current_tone}">{_e(result.current_title)}</span>
          </div>
          {_action_legend_html()}
          <div class="bb-robust-note">{_e(result.note)}</div>
        </section>
        """
    ).strip()


def _render_simulation_diagnostics(analysis: BayesianAnalysis) -> None:
    st.markdown(
        _section_head_html(
            "Simulation diagnostics",
            "Monte Carlo standard errors and an independent numerical check. These describe simulation accuracy, not posterior uncertainty.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(_simulation_diagnostics_html(analysis), unsafe_allow_html=True)


def _render_prior_sensitivity(result: PriorSensitivityResult, theme: str) -> None:
    st.markdown(
        _section_head_html(
            "Prior sensitivity analysis",
            "Compares your selected prior with uniform, Jeffreys, and symmetric weakly informative priors. The main analysis above still uses your selected prior.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(_prior_sensitivity_summary_html(result), unsafe_allow_html=True)
    st.markdown(
        _chart_head_html(
            "Probability B is better across priors",
            "Bars show P(B > A) for each prior and are colored by the resulting recommendation. Whiskers show ±1.96 Monte Carlo standard errors (simulation error only). The x-axis is zoomed to the tested range.",
        ),
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        prior_sensitivity_chart(result, theme=theme),
        theme=None,
        width="stretch",
        config=CHART_CONFIG,
        key="bb_chart_sensitivity",
    )
    st.markdown(_action_legend_html(), unsafe_allow_html=True)
    st.markdown(
        _chart_head_html(
            "Prior scenario comparison",
            "Each row is a full analysis with the same data, seed, and decision settings. Posterior intervals are equal-tailed 95% credible intervals.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(_prior_sensitivity_table_html(result), unsafe_allow_html=True)


def _render_decision_robustness(result: DecisionRobustnessResult, theme: str) -> None:
    st.markdown(
        _section_head_html(
            "Decision robustness analysis",
            "Shows how the recommendation changes across confidence thresholds and practical-equivalence margins while the statistical evidence stays fixed.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(_decision_robustness_summary_html(result), unsafe_allow_html=True)
    st.markdown(
        _chart_head_html(
            "Recommendation across decision settings",
            "Rows are confidence thresholds; columns are practical-equivalence margins in percentage points. Hover over a cell for the full recommendation and P(practical equivalence).",
        ),
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        decision_robustness_chart(result, theme=theme),
        theme=None,
        width="content",
        config=CHART_CONFIG,
        key="bb_chart_robustness",
    )
    st.markdown(_action_legend_html(), unsafe_allow_html=True)


def _footnote_html(analysis: BayesianAnalysis) -> str:
    inputs = analysis.inputs
    return dedent(
        f"""
        <div class="bb-footnote">
          <strong>How to read this:</strong> Posterior probabilities describe evidence under the Beta-Binomial model and the chosen prior; they are not proof of certainty. Credible intervals describe posterior uncertainty about the conversion rates. Monte Carlo standard errors describe numerical simulation error only; more draws can reduce that error but do not reduce uncertainty about the true rates. Expected regret is measured in percentage points (pp) of conversion rate and is the average loss across all draws, including zero loss when the chosen variant is best. The confidence threshold and practical-equivalence margin are decision heuristics, not error-rate guarantees. Decision metrics use {inputs.mc_samples:,} paired Monte Carlo draws per variant with random seed {inputs.seed}; a different seed can shift Monte Carlo estimates slightly. The model assumes independent observations and a constant conversion probability within each variant.
        </div>
        """
    ).strip()


def _error_html(errors: tuple[str, ...]) -> str:
    items = "".join(f"<li>{_e(message)}</li>" for message in errors)
    return dedent(
        f"""
        <div class="bb-error-card" role="alert">
          <div class="bb-error-icon" aria-hidden="true">!</div>
          <div>
            <div class="bb-error-title">Check your experiment inputs</div>
            <p class="bb-error-sub">No results were calculated. Fix the following and try again:</p>
            <ul class="bb-error-list">{items}</ul>
            <div class="bb-error-help">Valid ranges: visitors and conversions must be whole numbers with at least 1 visitor and no conversions above visitors. Prior α and β: 0.05 to 1,000,000. Confidence: greater than 0.50 and less than 1.00. Margin: 0.00 pp or more (below 100 pp). Monte Carlo samples: 100,000 to 2,000,000 per variant. Seed: 0 to 4,294,967,295.</div>
          </div>
        </div>
        """
    ).strip()


# --- Main ----------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="auto",
    )

    theme = _active_theme()
    if "workspace" not in st.session_state:
        theme = st.get_option("theme.base") or theme
    _inject_styles(theme)
    _init_state()

    # Reassign widget values so Streamlit retains them while another page is visible.
    for key in list(st.session_state):
        if key in WIDGET_DEFAULTS or key.startswith("lab_"):
            st.session_state[key] = st.session_state[key]
    st.sidebar.markdown(_sidebar_brand_html(), unsafe_allow_html=True)
    page = st.sidebar.selectbox("Workspace", lab.PAGES, key="workspace")
    try:
        render_page(page, theme)
    except (ValueError, ArithmeticError) as exc:
        st.error(str(exc))


def render_page(page: str, theme: str) -> None:
    if page in ("Variant comparison", "Experiment planning"):
        st.sidebar.button("Reset research inputs", on_click=_reset_lab)
        if page == "Variant comparison":
            lab.comparison()
        else:
            lab.planning()
        return
    raw_inputs = _render_sidebar()

    try:
        validated = validate_inputs(raw_inputs)
    except ValidationError as exc:
        st.markdown(
            _hero_html("Enter valid experiment inputs to calculate the posterior analysis."),
            unsafe_allow_html=True,
        )
        st.markdown(_error_html(exc.errors), unsafe_allow_html=True)
        st.stop()
        return

    if page == "Sequential evidence":
        lab.sequential(validated)
        return
    analysis = lab.latest("_ab", run_analysis, validated)
    if page == "Decision analysis":
        lab.decisions(analysis)
        return
    if page == "Prediction & priors":
        lab.prediction(analysis)
        return
    recommendation = recommend(analysis)

    show_sensitivity = bool(raw_inputs.get("show_sensitivity", True))
    show_robustness = bool(raw_inputs.get("show_robustness", True))
    sensitivity_result = (
        lab.latest("_sensitivity", analyze_prior_sensitivity, validated) if show_sensitivity else None
    )
    robustness_result = (
        evaluate_decision_robustness(analysis) if show_robustness else None
    )

    generated_at = datetime.now(timezone.utc)
    report = build_report(
        analysis,
        recommendation,
        generated_at=generated_at,
        prior_sensitivity=sensitivity_result,
        decision_robustness=robustness_result,
    )
    report_json = export_report_json(report)
    report_markdown = build_markdown_report(report)
    json_name = report_filename(generated_at, "json")
    markdown_name = report_filename(generated_at, "md")

    if page == "Reports":
        st.title("A/B reports")
        st.caption("Current sidebar settings. Download other analyses from their respective workspaces.")
        st.download_button("JSON report", report_json, json_name, "application/json", on_click="ignore")
        st.download_button("Markdown report", report_markdown, markdown_name, "text/markdown", on_click="ignore")
        rows = [asdict(arm) | {"prior_alpha": validated.prior_alpha, "prior_beta": validated.prior_beta}
                for arm in (analysis.variant_a, analysis.variant_b)]
        st.download_button("Variant CSV", csv_summary(rows), "ab.csv", "text/csv", on_click="ignore")
        st.caption("Scroll wide tables horizontally to see every column.")
        st.markdown(report_markdown)
        return
    total_visitors = validated.visitors_a + validated.visitors_b
    subtitle = (
        f"Variant A vs Variant B across {total_visitors:,} visitors. "
        f"Beta-Binomial inference with {validated.mc_samples:,} Monte Carlo draws per variant."
    )

    hero_left, hero_right = st.columns([0.76, 0.24], vertical_alignment="bottom", gap="medium")
    with hero_left:
        st.markdown(_hero_html(subtitle), unsafe_allow_html=True)
    with hero_right:
        st.download_button(
            "Download JSON report",
            data=report_json,
            file_name=json_name,
            mime="application/json",
            key="bb_download_report",
            width="stretch",
            icon=":material/download:",
            on_click="ignore",
        )
        st.download_button(
            "Download Markdown",
            data=report_markdown,
            file_name=markdown_name,
            mime="text/markdown",
            key="bb_download_markdown",
            width="stretch",
            icon=":material/article:",
            on_click="ignore",
        )

    st.markdown(_recommendation_html(analysis, recommendation), unsafe_allow_html=True)
    st.markdown(
        _section_head_html(
            "Results overview",
            "Observed data, exact posterior summaries, decision probabilities, practical equivalence, and expected regret. Notes show Monte Carlo standard errors where relevant.",
        ),
        unsafe_allow_html=True,
    )
    _render_metric_cards(analysis)
    _render_charts(analysis, theme)
    _render_simulation_diagnostics(analysis)
    diag = report["monte_carlo_diagnostics"]
    st.caption("95% simulation intervals " + " / ".join(
        f"{label} [{low:.5%}, {high:.5%}]" for label, (low, high) in diag["mc_intervals"].items()
    ))
    for warning in diag["warnings"]:
        st.warning(warning)
    if sensitivity_result is not None:
        _render_prior_sensitivity(sensitivity_result, theme)
    if robustness_result is not None:
        _render_decision_robustness(robustness_result, theme)
    st.markdown(_summary_html(analysis, theme), unsafe_allow_html=True)
    st.markdown(_footnote_html(analysis), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
