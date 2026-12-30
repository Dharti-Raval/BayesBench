"""Plotly views of joint draws, predictive counts and prior/posterior quantiles."""
import numpy as np
import plotly.graph_objects as go
from scipy.special import betaincinv

from experiments import Comparison
from bayes_engine import PosteriorParameters


def ranking_plot(result: Comparison) -> go.Figure:
    """Display joint win probabilities with pointwise simulation intervals."""
    rows = sorted(result.variants, key=lambda v: v.best)
    fig = go.Figure(go.Bar(
        y=[v.arm.name for v in rows], x=[v.best for v in rows], orientation="h",
        marker_color="#5361D5", customdata=[[v.regret * 100, *v.best_interval] for v in rows],
        error_x=dict(type="data", symmetric=False, thickness=2,
                     array=[v.best_interval[1]-v.best for v in rows],
                     arrayminus=[v.best-v.best_interval[0] for v in rows]),
        hovertemplate=("%{y}<br>Best %{x:.4%}<br>95% MC bounds %{customdata[1]:.5%} to "
                       "%{customdata[2]:.5%}<br>Expected regret %{customdata[0]:.5g} pp<extra></extra>")))
    fig.update_yaxes(type="category", automargin=True)
    return fig.update_layout(height=130 + len(rows)*40, xaxis_range=[0,1],
                             xaxis_tickformat=".0%", margin=dict(t=12,b=25,l=10,r=15))


def matrix_plot(result: Comparison, ranks: bool = False) -> go.Figure:
    names = [r.arm.name for r in result.variants]
    if ranks:
        x = [str(i + 1) for i in range(len(names))]
        z = [row.ranks for row in result.variants]
        hover = "%{y} · Rank %{x}<br>Probability %{z:.4%}"
        extra = None
    else:
        x = names
        z = [[c.superiority if i != j else None for j, c in enumerate(row)]
             for i, row in enumerate(result.matrix)]
        extra = [[[100*c.difference, c.equivalence, 100*c.regret] for c in row]
                 for row in result.matrix]
        hover = ("%{y} vs %{x}<br>P(row > column) %{z:.4%}"
                 "<br>Mean difference %{customdata[0]:+.5g} pp"
                 "<br>Within ROPE %{customdata[1]:.4%}"
                 "<br>Row regret %{customdata[2]:.5g} pp")
    fig = go.Figure(go.Heatmap(x=x, y=names, z=z, customdata=extra, zmin=0, zmax=1,
                               colorscale="Blues", colorbar=dict(tickformat=".0%"),
                               xgap=3, ygap=3, hoverongaps=False, texttemplate="%{z:.1%}",
                               hovertemplate=hover + "<extra></extra>"))
    fig.update_xaxes(type="category", side="top", automargin=True)
    fig.update_yaxes(type="category", autorange="reversed", automargin=True)
    return fig.update_layout(height=230 + 40*len(names), margin=dict(t=40, b=10, l=5, r=5))


def predictive_plot(pmf: np.ndarray) -> go.Figure:
    width = max(1, int(np.ceil(len(pmf) / 160)))
    start = np.arange(0, len(pmf), width)
    end = np.minimum(start + width - 1, len(pmf) - 1)
    fig = go.Figure(go.Bar(x=(start + end)/2, y=np.add.reduceat(pmf, start),
                           width=end - start + 1, customdata=np.c_[start, end],
                           hovertemplate="Counts %{customdata[0]}–%{customdata[1]}<br>Mass %{y:.5%}<extra></extra>"))
    return fig.update_layout(xaxis_title="Future conversions", yaxis_title="Probability per bin",
                             yaxis_tickformat=".1%", height=330)


def prior_plot(prior: PosteriorParameters, posterior: PosteriorParameters) -> go.Figure:
    fig = go.Figure()
    q = np.linspace(.001, .999, 501)
    for label, p in (("Prior", prior), ("Posterior", posterior)):
        fig.add_scatter(x=betaincinv(p.alpha, p.beta, q), y=q, mode="lines", name=label,
                        hovertemplate="Rate %{x:.6%}<br>Cumulative probability %{y:.2%}")
    return fig.update_layout(xaxis_title="Conversion rate", yaxis_title="Cumulative probability",
                             legend=dict(orientation="h", y=1.03, yanchor="bottom"),
                             margin=dict(t=55, b=60, l=58, r=18),
                             xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=350)
