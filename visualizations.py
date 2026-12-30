"""Interactive Plotly visualizations for BayesBench."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy.stats import beta as beta_distribution

from bayes_engine import BayesianAnalysis
from decision_engine import ACTION_TITLES, Action
from robustness import DecisionRobustnessResult
from sensitivity import PriorSensitivityResult, PriorSpec, format_prior_parameter

FONT_FAMILY = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"

# Hide the mode bar for a cleaner dashboard; hover, zoom, pan, and
# double-click-to-reset remain available.
CHART_CONFIG: dict[str, object] = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}

_THEME_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "text": "#0F172A",
        "muted": "#64748B",
        "grid": "rgba(15, 23, 42, 0.08)",
        "axis_line": "rgba(15, 23, 42, 0.16)",
        "zero": "#0F172A",
        "mean_line": "rgba(15, 23, 42, 0.55)",
        "color_a": "#4F46E5",
        "color_b": "#0D9488",
        "bar_a": "rgba(79, 70, 229, 0.74)",
        "bar_b": "rgba(13, 148, 136, 0.80)",
        "rope_fill": "rgba(100, 116, 139, 0.11)",
        "rope_text": "#475569",
        "row_a": "rgba(79, 70, 229, 0.045)",
        "row_b": "rgba(13, 148, 136, 0.050)",
        "observed": "#0F172A",
        "marker_edge": "#FFFFFF",
        "hover_bg": "#FFFFFF",
        "hover_border": "rgba(15, 23, 42, 0.14)",
        "decision_a": "#4F46E5",
        "decision_b": "#0D9488",
        "decision_collect": "#D97706",
        "decision_neutral": "#64748B",
        "heat_a": "#E0E7FF",
        "heat_b": "#CCFBF1",
        "heat_collect": "#FEF3C7",
        "heat_neutral": "#E2E8F0",
    },
    "dark": {
        "text": "#E5E7EB",
        "muted": "#94A3B8",
        "grid": "rgba(226, 232, 240, 0.09)",
        "axis_line": "rgba(226, 232, 240, 0.18)",
        "zero": "#F8FAFC",
        "mean_line": "rgba(226, 232, 240, 0.58)",
        "color_a": "#818CF8",
        "color_b": "#2DD4BF",
        "bar_a": "rgba(129, 140, 248, 0.74)",
        "bar_b": "rgba(45, 212, 191, 0.70)",
        "rope_fill": "rgba(148, 163, 184, 0.13)",
        "rope_text": "#CBD5E1",
        "row_a": "rgba(129, 140, 248, 0.075)",
        "row_b": "rgba(45, 212, 191, 0.070)",
        "observed": "#E2E8F0",
        "marker_edge": "#111827",
        "hover_bg": "#1F2937",
        "hover_border": "rgba(226, 232, 240, 0.16)",
        "decision_a": "#818CF8",
        "decision_b": "#2DD4BF",
        "decision_collect": "#F59E0B",
        "decision_neutral": "#94A3B8",
        "heat_a": "#312E81",
        "heat_b": "#134E4A",
        "heat_collect": "#78350F",
        "heat_neutral": "#334155",
    },
}


def _tokens(theme: str) -> dict[str, str]:
    return _THEME_TOKENS["dark" if theme == "dark" else "light"]


def _hex_to_rgba(color: str, alpha: float) -> str:
    value = color.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def _percent_tickformat(span: float) -> str:
    """Choose percent-tick precision that fits the visible axis span."""

    span_percent = max(abs(span) * 100.0, 1e-12)
    if span_percent >= 2.0:
        return ".1%"
    if span_percent >= 0.2:
        return ".2%"
    if span_percent >= 0.02:
        return ".3%"
    if span_percent >= 0.002:
        return ".4%"
    return ".5%" if span_percent > .0002 else ".9%"


def _share_tickformat(max_share: float) -> str:
    if max_share >= 0.05:
        return ".0%"
    if max_share >= 0.005:
        return ".1%"
    return ".2%"


def _base_layout(
    tokens: dict[str, str],
    *,
    height: int,
    margin_top: int,
    legend_y: float = 1.08,
    show_legend: bool = True,
    margin_left: int = 62,
    margin_right: int = 18,
    margin_bottom: int = 46,
) -> dict[str, object]:
    layout: dict[str, object] = {
        "height": height,
        "font": {"family": FONT_FAMILY, "size": 12, "color": tokens["text"]},
        "paper_bgcolor": "rgba(0, 0, 0, 0)",
        "plot_bgcolor": "rgba(0, 0, 0, 0)",
        "margin": {
            "l": margin_left,
            "r": margin_right,
            "t": margin_top,
            "b": margin_bottom,
        },
        "hoverlabel": {
            "bgcolor": tokens["hover_bg"],
            "bordercolor": tokens["hover_border"],
            "font": {"family": FONT_FAMILY, "size": 12, "color": tokens["text"]},
            "align": "left",
        },
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": legend_y,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0, 0, 0, 0)",
            "font": {"family": FONT_FAMILY, "size": 11.5, "color": tokens["muted"]},
            "itemsizing": "constant",
            "itemwidth": 30,
            "tracegroupgap": 8,
        },
        "colorway": [tokens["color_a"], tokens["color_b"]],
    }
    return layout


def _axis_title(text: str, tokens: dict[str, str]) -> dict[str, object]:
    return {
        "text": text,
        "font": {"family": FONT_FAMILY, "size": 12, "color": tokens["muted"]},
        "standoff": 10,
    }


def _tick_style(tokens: dict[str, str]) -> dict[str, object]:
    return {
        "tickfont": {"family": FONT_FAMILY, "size": 11, "color": tokens["muted"]},
        "tickcolor": tokens["axis_line"],
        "ticks": "outside",
        "ticklen": 4,
        "showline": True,
        "linecolor": tokens["axis_line"],
        "linewidth": 1,
        "zeroline": False,
        "automargin": True,
    }


def _grid_style(tokens: dict[str, str]) -> dict[str, object]:
    return {
        "showgrid": True,
        "gridcolor": tokens["grid"],
        "gridwidth": 1,
        "griddash": "solid",
    }


def _no_grid(tokens: dict[str, str]) -> dict[str, object]:
    return {
        "showgrid": False,
        "gridcolor": tokens["grid"],
        "gridwidth": 1,
    }


def posterior_distribution_chart(
    analysis: BayesianAnalysis,
    theme: str = "light",
    height: int = 430,
) -> go.Figure:
    """Plot analytical Beta posterior density curves for variants A and B."""

    tokens = _tokens(theme)
    variant_a = analysis.variant_a
    variant_b = analysis.variant_b

    aa, ab = variant_a.posterior_alpha, variant_a.posterior_beta
    ba, bb = variant_b.posterior_alpha, variant_b.posterior_beta

    tail = 0.0005
    low = min(
        float(beta_distribution.ppf(tail, aa, ab)),
        float(beta_distribution.ppf(tail, ba, bb)),
    )
    high = max(
        float(beta_distribution.ppf(1.0 - tail, aa, ab)),
        float(beta_distribution.ppf(1.0 - tail, ba, bb)),
    )
    span = max(high - low, 1e-9)
    pad = span * 0.10
    x_min = max(0.0, low - pad)
    x_max = min(1.0, high + pad)
    if min(aa, ab, ba, bb) < 1:
        # Unbounded endpoint densities obscure the bulk. Show the CDF instead.
        fig = go.Figure()
        q = np.linspace(.0005, .9995, 501)
        for name, a, b, color in (("A", aa, ab, tokens["color_a"]),
                                  ("B", ba, bb, tokens["color_b"])):
            fig.add_scatter(x=beta_distribution.ppf(q, a, b), y=q, name=f"Variant {name}",
                            mode="lines", line_color=color,
                            hovertemplate="Rate %{x:.8%}<br>Cumulative probability %{y:.3%}")
        fig.update_layout(**_base_layout(tokens, height=height, margin_top=82, legend_y=1.10))
        fig.update_xaxes(title="Conversion rate", tickformat=_percent_tickformat(span))
        fig.update_yaxes(title="Cumulative probability", range=[0, 1], tickformat=".0%")
        return fig

    # Include each peak even for separated, highly concentrated posteriors.
    q = np.linspace(tail, 1 - tail, 321)
    x = np.unique(np.concatenate((np.linspace(x_min, x_max, 640),
                                  beta_distribution.ppf(q, aa, ab),
                                  beta_distribution.ppf(q, ba, bb))))
    x = x[(x > 0) & (x < 1)]
    y_a = beta_distribution.pdf(x, aa, ab)
    y_b = beta_distribution.pdf(x, ba, bb)
    max_density = max(float(np.max(y_a)), float(np.max(y_b)), 1e-12)

    fig = go.Figure()
    variants = (
        ("A", variant_a, tokens["color_a"], y_a),
        ("B", variant_b, tokens["color_b"], y_b),
    )

    for name, variant, color, density in variants:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=density,
                mode="lines",
                name=f"Variant {name}",
                line={"color": color, "width": 3},
                fill="tozeroy",
                fillcolor=_hex_to_rgba(color, 0.13),
                hovertemplate=(
                    f"<b>Variant {name}</b><br>Conversion rate: %{{x:.3%}}"
                    "<br>Density: %{y:.2f}<extra></extra>"
                ),
            )
        )

    for name, variant, color, _ in variants:
        mean = variant.posterior_mean
        mean_density = float(
            beta_distribution.pdf(mean, variant.posterior_alpha, variant.posterior_beta)
        )
        fig.add_trace(
            go.Scatter(
                x=[mean, mean],
                y=[0.0, mean_density],
                mode="lines",
                name=f"{name} mean · {mean * 100:.2f}%",
                line={
                    "color": color,
                    "width": 1.7,
                    "dash": "dot" if name == "A" else "dash",
                },
                hovertemplate=(
                    f"<b>Variant {name} posterior mean</b><br>"
                    f"{mean:.3%}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        **_base_layout(tokens, height=height, margin_top=82, legend_y=1.10),
        hovermode="x unified",
        hoverdistance=80,
        xaxis={
            **_tick_style(tokens),
            **_no_grid(tokens),
            "title": _axis_title("Conversion rate", tokens),
            "range": [x_min, x_max],
            "tickformat": _percent_tickformat(x_max - x_min),
            "fixedrange": False,
        },
        yaxis={
            **_tick_style(tokens),
            **_grid_style(tokens),
            "title": _axis_title("Posterior density", tokens),
            "range": [0.0, max_density * 1.14],
            "tickformat": ",.2f" if max_density < 100 else ",.0f",
        },
    )
    return fig


def difference_distribution_chart(
    analysis: BayesianAnalysis,
    theme: str = "light",
    height: int = 410,
) -> go.Figure:
    """Plot the Monte Carlo posterior distribution of pB - pA."""

    tokens = _tokens(theme)
    diff = np.asarray(analysis.difference_samples, dtype=np.float64)
    rope = analysis.inputs.rope_threshold

    if diff.size == 0:
        raise ValueError("Analysis contains no difference samples to plot.")

    q_low, q_high = np.quantile(diff, [0.0005, 0.9995])
    q_low = float(q_low)
    q_high = float(q_high)
    data_span = q_high - q_low
    if data_span <= 0.0:
        data_span = max(abs(analysis.difference.mean) * 0.02, 1e-4)

    bin_low = q_low - 0.08 * data_span
    bin_high = q_high + 0.08 * data_span
    edges = np.linspace(bin_low, bin_high, 65)
    counts, edges = np.histogram(diff, bins=edges)
    shares = counts.astype(np.float64) / float(diff.size)
    centers = (edges[:-1] + edges[1:]) * 0.5
    bin_width = float(edges[1] - edges[0])
    customdata = np.column_stack([edges[:-1], edges[1:]])
    max_share = max(float(np.max(shares)), 1e-9)

    # Always show zero, even when the whole posterior is far from it.
    axis_low = min(0.0, bin_low)
    axis_high = max(0.0, bin_high)
    base_span = max(axis_high - axis_low, 1e-6)
    if bin_low >= 0.0:
        axis_low = -0.045 * base_span
    if bin_high <= 0.0:
        axis_high = 0.045 * base_span
    axis_span = axis_high - axis_low
    zero_fraction = (0.0 - axis_low) / axis_span

    if zero_fraction < 0.1:
        zero_anchor = "left"
    elif zero_fraction > 0.9:
        zero_anchor = "right"
    else:
        zero_anchor = "center"

    fig = go.Figure()

    negative = centers < 0.0
    positive = ~negative
    hover_template = (
        "pB − pA: %{customdata[0]:+.3%} to %{customdata[1]:+.3%}"
        "<br>Share of samples: %{y:.3%}<extra></extra>"
    )

    if np.any(negative):
        fig.add_trace(
            go.Bar(
                x=centers[negative],
                y=shares[negative],
                width=bin_width * 0.96,
                name="Favors A",
                marker={"color": tokens["bar_a"], "line": {"width": 0}},
                customdata=customdata[negative],
                hovertemplate=hover_template,
            )
        )
    if np.any(positive):
        fig.add_trace(
            go.Bar(
                x=centers[positive],
                y=shares[positive],
                width=bin_width * 0.96,
                name="Favors B",
                marker={"color": tokens["bar_b"], "line": {"width": 0}},
                customdata=customdata[positive],
                hovertemplate=hover_template,
            )
        )

    # Reference regions and lines.
    if rope > 0.0:
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=-rope,
            x1=rope,
            y0=0.0,
            y1=1.0,
            line={"width": 0},
            fillcolor=tokens["rope_fill"],
            layer="below",
        )

    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=0.0,
        x1=0.0,
        y0=0.0,
        y1=1.0,
        line={"color": tokens["zero"], "width": 2.2},
        layer="above",
    )
    mean_difference = analysis.difference.mean
    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=mean_difference,
        x1=mean_difference,
        y0=0.0,
        y1=1.0,
        line={"color": tokens["mean_line"], "width": 1.6, "dash": "dash"},
        layer="above",
    )

    # Legend entries for the reference lines (no plotted points).
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="No difference (0)",
            line={"color": tokens["zero"], "width": 2.2},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"Mean ({mean_difference * 100:+.2f} pp)",
            line={"color": tokens["mean_line"], "width": 1.6, "dash": "dash"},
            hoverinfo="skip",
        )
    )

    fig.add_annotation(
        x=0.0,
        y=1.018,
        xref="x",
        yref="paper",
        text="<b>Zero · no difference</b>",
        showarrow=False,
        xanchor=zero_anchor,
        yanchor="bottom",
        font={"family": FONT_FAMILY, "size": 11, "color": tokens["text"]},
    )

    if rope > 0.0:
        if zero_fraction < 0.2:
            rope_anchor = "left"
        elif zero_fraction > 0.8:
            rope_anchor = "right"
        else:
            rope_anchor = "center"
        fig.add_annotation(
            x=float(np.clip(0.0, axis_low, axis_high)),
            y=0.945,
            xref="x",
            yref="paper",
            text=f"ROPE ±{rope * 100:.2f} pp",
            showarrow=False,
            xanchor=rope_anchor,
            yanchor="top",
            font={"family": FONT_FAMILY, "size": 10.5, "color": tokens["rope_text"]},
        )

    fig.update_layout(
        **_base_layout(tokens, height=height, margin_top=92, legend_y=1.135),
        barmode="overlay",
        bargap=0.0,
        hovermode="closest",
        xaxis={
            **_tick_style(tokens),
            **_no_grid(tokens),
            "title": _axis_title("pB − pA (percentage points)", tokens),
            "range": [axis_low, axis_high],
            "tickformat": _percent_tickformat(axis_span),
        },
        yaxis={
            **_tick_style(tokens),
            **_grid_style(tokens),
            "title": _axis_title("Share of posterior samples", tokens),
            "range": [0.0, max_share * 1.18],
            "tickformat": _share_tickformat(max_share),
        },
    )
    return fig


def credible_interval_chart(
    analysis: BayesianAnalysis,
    theme: str = "light",
    height: int = 410,
) -> go.Figure:
    """Compare posterior means, 95% credible intervals, and observed rates."""

    tokens = _tokens(theme)
    rows = (
        ("A", "Variant A", analysis.variant_a, tokens["color_a"], 1.0, tokens["row_a"]),
        ("B", "Variant B", analysis.variant_b, tokens["color_b"], 0.0, tokens["row_b"]),
    )

    fig = go.Figure()

    # Row backgrounds make the two horizontal comparisons easy to scan.

    for _, _, _, _, y_pos, row_fill in rows:
        fig.add_shape(
            type="rect",
            xref="paper",
            yref="y",
            x0=0.0,
            x1=1.0,
            y0=y_pos - 0.5,
            y1=y_pos + 0.5,
            line={"width": 0},
            fillcolor=row_fill,
            layer="below",
        )

    # Credible intervals with posterior mean markers.
    for key, label, variant, color, y_pos, _ in rows:
        fig.add_trace(
            go.Scatter(
                x=[variant.posterior_mean],
                y=[y_pos],
                mode="markers",
                name=f"{key} · 95% CI",
                legendgroup=f"variant_{key}",
                marker={
                    "size": 12,
                    "color": color,
                    "line": {"width": 2, "color": tokens["marker_edge"]},
                },
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [variant.credible_upper - variant.posterior_mean],
                    "arrayminus": [variant.posterior_mean - variant.credible_lower],
                    "color": color,
                    "thickness": 3,
                    "width": 12,
                },
                customdata=[
                    [
                        variant.credible_lower,
                        variant.credible_upper,
                        variant.observed_rate,
                        variant.posterior_median,
                    ]
                ],
                hovertemplate=(
                    f"<b>{label}</b><br>Posterior mean: %{{x:.3%}}"
                    "<br>95% CI: %{customdata[0]:.3%} to %{customdata[1]:.3%}"
                    "<br>Posterior median: %{customdata[3]:.3%}"
                    "<br>Observed rate: %{customdata[2]:.3%}<extra></extra>"
                ),
            )
        )

    # Observed conversion rate markers: one legend entry for both variants.
    for key, label, variant, _, y_pos, _ in rows:
        fig.add_trace(
            go.Scatter(
                x=[variant.observed_rate],
                y=[y_pos],
                mode="markers",
                name="Observed rate",
                legendgroup="observed",
                showlegend=(key == "A"),
                marker={
                    "symbol": "diamond",
                    "size": 10,
                    "color": tokens["observed"],
                    "line": {"width": 1.5, "color": tokens["marker_edge"]},
                },
                customdata=[[variant.credible_lower, variant.credible_upper]],
                hovertemplate=(
                    f"<b>{label} observed</b><br>Conversion rate: %{{x:.3%}}"
                    "<br>Posterior 95% CI: %{customdata[0]:.3%} to "
                    "%{customdata[1]:.3%}<extra></extra>"
                ),
            )
        )

    points: list[float] = []
    for _, _, variant, _, _, _ in rows:
        points.extend(
            [
                variant.credible_lower,
                variant.credible_upper,
                variant.observed_rate,
                variant.posterior_mean,
            ]
        )
    low = min(points)
    high = max(points)
    span = high - low
    if span <= 0.0:
        span = 0.01
    pad = span * 0.14
    x_min = max(0.0, low - pad)
    x_max = min(1.0, high + pad)

    fig.update_layout(
        **_base_layout(tokens, height=height, margin_top=66, legend_y=1.06),
        hovermode="closest",
        xaxis={
            **_tick_style(tokens),
            **_grid_style(tokens),
            "title": _axis_title("Conversion rate", tokens),
            "range": [x_min, x_max],
            "tickformat": _percent_tickformat(x_max - x_min),
        },
        yaxis={
            "tickfont": {"family": FONT_FAMILY, "size": 12, "color": tokens["text"]},
            "tickmode": "array",
            "tickvals": [1.0, 0.0],
            "ticktext": ["Variant A", "Variant B"],
            "range": [-0.6, 1.6],
            "showgrid": False,
            "zeroline": False,
            "showline": False,
            "ticks": "",
            "automargin": True,
            "fixedrange": True,
        },
    )
    return fig


# --- Prior sensitivity and decision robustness --------------------------------

_ACTION_ORDER: tuple[Action, ...] = (
    "choose_a",
    "choose_b",
    "collect_more_data",
    "no_meaningful_difference",
)
_ACTION_TOKEN_KEYS: dict[Action, str] = {
    "choose_a": "decision_a",
    "choose_b": "decision_b",
    "collect_more_data": "decision_collect",
    "no_meaningful_difference": "decision_neutral",
}
_ACTION_CODES: dict[Action, int] = {
    "choose_a": 0,
    "choose_b": 1,
    "collect_more_data": 2,
    "no_meaningful_difference": 3,
}
_ROBUSTNESS_SHORT_LABELS: dict[Action, str] = {
    "choose_a": "Choose A",
    "choose_b": "Choose B",
    "collect_more_data": "Collect<br>more data",
    "no_meaningful_difference": "No diff.<br>claimed",
}


def _action_color(tokens: dict[str, str], action: Action) -> str:
    return tokens[_ACTION_TOKEN_KEYS[action]]


def _confidence_label(value: float) -> str:
    text = f"{float(value) * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _margin_label(value: float) -> str:
    text = f"{float(value) * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text} pp"


def _chart_prior_label(spec: PriorSpec) -> str:
    """Short prior labels for the chart; the table keeps full labels."""

    short_names = {
        "uniform": "Uniform",
        "jeffreys": "Jeffreys",
        "weakly_informative": "Symmetric",
        "user": "Your prior",
    }
    key = getattr(spec, "key", "")
    label = short_names.get(key, getattr(spec, "label", "Prior"))
    return (
        f"{label} · Beta({format_prior_parameter(getattr(spec, 'alpha'))}, "
        f"{format_prior_parameter(getattr(spec, 'beta'))})"
    )


def prior_sensitivity_chart(
    result: PriorSensitivityResult,
    theme: str = "light",
    height: int | None = None,
) -> go.Figure:
    """Compare P(B > A) across the tested priors.

    Bars are colored by the recommendation under each prior. Whiskers show
    ±1.96 Monte Carlo standard errors for P(B > A); they represent simulation
    error only, not posterior uncertainty.
    """

    tokens = _tokens(theme)
    scenarios = result.scenarios
    labels = [_chart_prior_label(scenario.spec) for scenario in scenarios]
    if height is None:
        height = max(280, 118 + 48 * len(scenarios))

    fig = go.Figure()
    for action in _ACTION_ORDER:
        matching = [
            scenario
            for scenario in scenarios
            if scenario.recommendation.action == action
        ]
        if not matching:
            continue

        x_values: list[float] = []
        y_values: list[str] = []
        customdata: list[list[str]] = []
        error_plus: list[float] = []
        error_minus: list[float] = []
        for scenario in matching:
            analysis = scenario.analysis
            p_b = analysis.probability_b_better
            p_a = analysis.probability_a_better
            p_rope = analysis.probability_practical_equivalence
            se_b = (
                analysis.diagnostics.se_probability_b_better
                if analysis.diagnostics is not None
                else 0.0
            )
            whisker = 1.96 * se_b
            x_values.append(p_b)
            y_values.append(_chart_prior_label(scenario.spec))
            error_plus.append(max(0.0, min(1.0 - p_b, whisker)))
            error_minus.append(max(0.0, min(p_b, whisker)))
            customdata.append(
                [
                    f"P(A &gt; B): {p_a * 100:.2f}%",
                    f"P(practical equivalence): {p_rope * 100:.2f}%",
                    (
                        f"Regret if A: {analysis.expected_regret_a * 100:.2f} pp "
                        f"| if B: {analysis.expected_regret_b * 100:.2f} pp"
                    ),
                    (
                        f"Posterior mean A: {analysis.variant_a.posterior_mean * 100:.2f}% "
                        f"| B: {analysis.variant_b.posterior_mean * 100:.2f}%"
                    ),
                    (
                        "95% CI A: "
                        f"{analysis.variant_a.credible_lower * 100:.2f}%–"
                        f"{analysis.variant_a.credible_upper * 100:.2f}% | B: "
                        f"{analysis.variant_b.credible_lower * 100:.2f}%–"
                        f"{analysis.variant_b.credible_upper * 100:.2f}%"
                    ),
                    f"Decision: {scenario.recommendation.title}",
                    f"MCSE for P(B &gt; A): ±{se_b * 100:.4f} pp",
                ]
            )

        fig.add_trace(
            go.Bar(
                x=x_values,
                y=y_values,
                orientation="h",
                name=ACTION_TITLES[action],
                marker={"color": _action_color(tokens, action), "line": {"width": 0}},
                width=0.56,
                text=[f"{value * 100:.2f}%" for value in x_values],
                textposition="inside",
                insidetextanchor="end",
                textfont={"family": FONT_FAMILY, "size": 10.0, "color": "#FFFFFF"},
                cliponaxis=False,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{y}</b><br>P(B &gt; A): %{x:.2%}"
                    "<br>%{customdata[0]}<br>%{customdata[1]}"
                    "<br>%{customdata[2]}<br>%{customdata[3]}"
                    "<br>%{customdata[4]}<br>%{customdata[5]}"
                    "<br>%{customdata[6]}<extra></extra>"
                ),
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": error_plus,
                    "arrayminus": error_minus,
                    "color": tokens["muted"],
                    "thickness": 1.4,
                    "width": 4,
                },
            )
        )

    threshold = result.user_scenario.analysis.inputs.confidence_threshold
    probabilities = [scenario.analysis.probability_b_better for scenario in scenarios]
    axis_low = max(0.0, min(min(probabilities), threshold) - 0.02)
    axis_high = min(1.0, max(max(probabilities), threshold) + 0.02)
    if axis_high - axis_low < 0.05:
        midpoint = (axis_low + axis_high) / 2.0
        axis_low = max(0.0, midpoint - 0.025)
        axis_high = min(1.0, midpoint + 0.025)
    if axis_low <= 0.5 <= axis_high:
        fig.add_shape(
            type="line",
            xref="x",
            yref="paper",
            x0=0.5,
            x1=0.5,
            y0=0.0,
            y1=1.0,
            line={"color": tokens["muted"], "width": 1.2, "dash": "dot"},
            layer="below",
        )
        fig.add_annotation(
            x=0.5,
            y=1.015,
            xref="x",
            yref="paper",
            text="50%",
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font={"family": FONT_FAMILY, "size": 10.5, "color": tokens["muted"]},
        )
    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=threshold,
        x1=threshold,
        y0=0.0,
        y1=1.0,
        line={"color": tokens["text"], "width": 1.4, "dash": "dash"},
        layer="below",
    )
    fig.add_annotation(
        x=threshold,
        y=1.075,
        xref="x",
        yref="paper",
        text=f"Rule threshold {threshold * 100:.2f}%",
        showarrow=False,
        xanchor="right" if threshold > 0.75 else "left",
        yanchor="bottom",
        font={"family": FONT_FAMILY, "size": 10.5, "color": tokens["text"]},
    )

    fig.update_layout(
        **_base_layout(
            tokens,
            height=height,
            margin_top=58,
            show_legend=False,
        ),
        hovermode="closest",
        xaxis={
            **_tick_style(tokens),
            **_no_grid(tokens),
            "title": _axis_title("Probability B is better than A", tokens),
            "range": [axis_low, axis_high],
            "tickformat": ".0%",
        },
        yaxis={
            **_tick_style(tokens),
            **_no_grid(tokens),
            "categoryorder": "array",
            "categoryarray": labels,
            "autorange": "reversed",
            "showline": False,
            "ticks": "",
            "tickfont": {
                "family": FONT_FAMILY,
                "size": 11,
                "color": tokens["text"],
            },
        },
    )
    return fig


def decision_robustness_chart(
    result: DecisionRobustnessResult,
    theme: str = "light",
    height: int = 390,
    width: int = 900,
) -> go.Figure:
    """Show the recommendation across confidence thresholds and margins."""

    tokens = _tokens(theme)
    x_labels = [f"{margin * 100:.2f} pp" for margin in result.margins]
    y_labels = [_confidence_label(value) for value in result.thresholds]

    z: list[list[int]] = []
    text: list[list[str]] = []
    customdata: list[list[list[str]]] = []
    for row in result.rows:
        z_row: list[int] = []
        text_row: list[str] = []
        custom_row: list[list[str]] = []
        for cell in row.cells:
            z_row.append(_ACTION_CODES[cell.action])
            text_row.append(_ROBUSTNESS_SHORT_LABELS[cell.action])
            custom_row.append(
                [
                    _margin_label(cell.margin),
                    _confidence_label(cell.confidence_threshold),
                    f"{cell.probability_practical_equivalence * 100:.2f}%",
                    cell.title,
                ]
            )
        z.append(z_row)
        text.append(text_row)
        customdata.append(custom_row)

    colorscale = [
        [0.0, tokens["heat_a"]],
        [0.2499, tokens["heat_a"]],
        [0.25, tokens["heat_b"]],
        [0.4999, tokens["heat_b"]],
        [0.5, tokens["heat_collect"]],
        [0.7499, tokens["heat_collect"]],
        [0.75, tokens["heat_neutral"]],
        [1.0, tokens["heat_neutral"]],
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            textfont={"family": FONT_FAMILY, "size": 9.0, "color": tokens["text"]},
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[3]}</b><br>Confidence threshold: "
                "%{customdata[1]}<br>Margin: %{customdata[0]}"
                "<br>P(practical equivalence): %{customdata[2]}<extra></extra>"
            ),
            colorscale=colorscale,
            zmin=-0.5,
            zmax=3.5,
            xgap=2,
            ygap=4,
            showscale=False,
            hoverongaps=False,
        )
    )

    current_row_index = next(
        (
            index
            for index, row in enumerate(result.rows)
            if abs(row.confidence_threshold - result.current_confidence_threshold) < 1e-12
        ),
        0,
    )
    current_col_index = next(
        (
            index
            for index, cell in enumerate(result.rows[current_row_index].cells)
            if cell.is_current
        ),
        0,
    )
    fig.add_annotation(
        x=x_labels[current_col_index],
        y=y_labels[current_row_index],
        xref="x",
        yref="y",
        text="Your setting",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.0,
        arrowwidth=1.5,
        arrowcolor=tokens["text"],
        ax=-34 if current_col_index >= len(x_labels) - 1 else 34,
        ay=-30 if current_row_index == 0 else 30,
        font={"family": FONT_FAMILY, "size": 10.5, "color": tokens["text"]},
        bgcolor=tokens["hover_bg"],
        bordercolor=tokens["hover_border"],
        borderwidth=1,
        borderpad=4,
    )

    fig.update_layout(
        **_base_layout(
            tokens,
            height=height,
            margin_top=24,
            show_legend=False,
            margin_left=46,
            margin_right=10,
        ),
        width=width,
        hovermode="closest",
        xaxis={
            **_tick_style(tokens),
            **_no_grid(tokens),
            "title": _axis_title("Practical-equivalence margin", tokens),
            "type": "category",
            "categoryorder": "array",
            "categoryarray": x_labels,
            "showline": False,
            "ticks": "",
        },
        yaxis={
            **_tick_style(tokens),
            **_no_grid(tokens),
            "title": _axis_title("Confidence threshold", tokens),
            "type": "category",
            "categoryorder": "array",
            "categoryarray": y_labels,
            "autorange": "reversed",
            "showline": False,
            "ticks": "",
        },
    )
    return fig
