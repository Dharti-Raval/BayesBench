"""Additional Streamlit workflows. No simulation runs at import time."""
from dataclasses import asdict
from typing import Callable

import plotly.graph_objects as go
import streamlit as st

from bayes_engine import BayesianAnalysis, PosteriorParameters, AnalysisInputs
from experiments import Arm, compare_arms, prior_from_mean, prior_shapes, utility, mc_interval
from forecast import plan, predict
from information import sample_information
from research_charts import matrix_plot, predictive_plot, prior_plot, ranking_plot
from research_reports import (comparison_report, comparison_markdown, csv_summary,
                              supplement)
from sequential import evolution
from utils import export_report_json


PAGES = ("A/B overview", "Variant comparison", "Decision analysis", "Prediction & priors",
         "Experiment planning", "Sequential evidence", "Reports")


def latest(key: str, fn: Callable, *args):
    """Retain just the latest result per session and workflow."""
    cached = st.session_state.get(key)
    if cached is None or cached[0] != args:
        with st.spinner("Calculating…"):
            cached = args, fn(*args)
            st.session_state[key] = cached
    return cached[1]


def download(report: dict) -> None:
    st.download_button("Download JSON", export_report_json(report),
                       "bayesbench-" + report["analysis"].lower().replace(" ", "-") + ".json",
                       "application/json", on_click="ignore")


def prior_controls() -> PosteriorParameters:
    mode = st.selectbox("Analysis prior", ["Uniform", "Jeffreys", "Weak symmetric",
                                          "Custom Beta", "Mean and effective sample size"], key="lab_prior")
    if mode.startswith("Mean"):
        mean = st.number_input("Prior mean", .001, .999, .1, format="%.3f", key="lab_prior_mean")
        strength = st.number_input("Effective sample size", .1, 1e6, 10., key="lab_effective_sample_size")
        p = prior_from_mean(mean, strength)
    elif mode == "Custom Beta":
        p = prior_shapes(st.number_input("Alpha", .05, 1e6, 1., key="lab_alpha"),
                         st.number_input("Beta", .05, 1e6, 1., key="lab_beta"))
    else:
        shape = {"Uniform": 1., "Jeffreys": .5, "Weak symmetric": 2.}[mode]
        p = prior_shapes(shape, shape)
    st.caption(f"Beta({p.alpha:g}, {p.beta:g}) · Larger effective counts pull estimates toward the prior mean.")
    return p


def comparison() -> None:
    st.title("Variant comparison")
    st.caption("Independent experiment · Edit counts or names below. Probabilities use all variants in each draw.")
    with st.sidebar:
        prior = prior_controls()
        individual = st.checkbox("Separate priors", key="lab_separate")
        rope = st.number_input("ROPE half-width (pp)", 0., 99.99, 1., key="lab_rope_half_width_pp") / 100
        draws = st.select_slider("Draws per arm", [50_000, 100_000, 200_000, 500_000, 2_000_000], 100_000, key="lab_draws_per_arm")
        seed = st.number_input("Joint seed", 0, 2**32 - 1, 42, key="lab_joint_seed")
    ids = st.session_state.setdefault("lab_ids", [0, 1, 2])
    arms = []
    for i in ids:
        cols = st.columns([2, 2, 2] + ([1.4, 1.4] if individual else []) + [1], vertical_alignment="bottom")
        name = cols[0].text_input("Variant", chr(65+i) if i < 26 else f"Arm {i+1}", key=f"lab_name{i}")
        n = cols[1].number_input("Visitors", 1, 10**9, 1250 if i != 1 else 1230, key=f"lab_n{i}")
        s = cols[2].number_input("Conversions", 0, 10**9, [140,185,172][i] if i < 3 else 0, key=f"lab_s{i}")
        p = prior
        if individual:
            p = prior_shapes(cols[3].number_input("α", .05, 1e6, prior.alpha, key=f"lab_a{i}"),
                             cols[4].number_input("β", .05, 1e6, prior.beta, key=f"lab_b{i}"))
        if cols[-1].button("Remove", key=f"remove{i}", disabled=len(ids) <= 2):
            ids.remove(i)
            st.rerun()
        arms.append(Arm(name, n, s, p))
    if st.button("Add variant", disabled=len(ids) >= 10):
        index = st.session_state.get("lab_next", 3)
        ids.append(index)
        st.session_state.lab_next = index + 1
        st.rerun()
    result = latest("_joint", compare_arms, tuple(arms), draws, seed, rope)
    report = comparison_report(result)
    rows = report["results"]["summary"]
    st.subheader("Probability of being best")
    st.caption("Whiskers show 95% simulation intervals. Table rates and regret are fractions. Lower and upper are 95% posterior limits.")
    st.plotly_chart(ranking_plot(result))
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_order=["variant","best","regret","observed","mean","median","lower95","upper95",
                               "best_mc_low","best_mc_high","visitors","conversions","alpha","beta",
                               "prior_alpha","prior_beta"])
    if result.tied_draws:
        st.warning(f"{result.tied_draws} draws had numerical ties. Rank ties use random priorities.")
    st.caption("Zero observed wins do not exclude a rare win. Use the best_mc bounds in the table.")
    st.subheader("Pairwise superiority")
    st.caption("Each cell gives P(row > column). Hover for uplift, equivalence and the expected loss of choosing the row.")
    st.plotly_chart(matrix_plot(result))
    st.subheader("Rank probability")
    st.caption("Columns run from best (1) to last. Each row sums to one before rounding.")
    st.plotly_chart(matrix_plot(result, True))
    json_col, md_col, csv_col = st.columns(3)
    with json_col:
        download(report)
    md_col.download_button("Markdown report", comparison_markdown(report), "variants.md", "text/markdown", on_click="ignore")
    csv_col.download_button("Variant CSV", csv_summary(rows), "variants.csv", "text/csv", on_click="ignore")


def planning() -> None:
    st.title("Experiment planning")
    st.write("Simulate fixed conversion rates. All challengers share the specified absolute uplift over control.")
    with st.sidebar:
        prior = prior_controls()
        seed = st.number_input("Planning seed", 0, 2**32 - 1, 42, key="lab_planning_seed")
    l, r = st.columns(2)
    baseline = l.number_input("Control rate (%)", 0., 100., 10., key="lab_control_rate") / 100
    uplift = r.number_input("Expected uplift (pp)", -100., 100., 3., key="lab_expected_uplift_pp") / 100
    minimum = l.number_input("Minimum gain (pp)", 0., 100., 1., key="lab_minimum_gain_pp") / 100
    threshold = r.slider("Posterior threshold", .51, .999, .95, .001, format="%.3f", key="lab_posterior_threshold")
    traffic = l.number_input("Visitors per day", 2, 10**6, 2000, key="lab_visitors_per_day")
    days = r.number_input("Maximum days", 1, 365, 30, key="lab_maximum_days")
    weights = st.text_input("Traffic weights · control first, one number per variant", "1, 1", key="lab_traffic_weights")
    shares = tuple(float(v) for v in weights.split(","))
    if not 2 <= len(shares) <= 10 or not sum(shares) > 0:
        raise ValueError("Provide positive weights for 2 to 10 variants.")
    allocation = tuple(v / sum(shares) for v in shares)
    result = latest("_plan", plan, baseline, uplift, minimum, allocation, traffic, days, prior, threshold, 2000, seed)
    note = ("2,000 fixed-rate simulations. Stop at the first scheduled look where any challenger’s lower "
            "bound exceeds the control upper bound plus the minimum, or at the cap. One-sided tail per "
            "arm is (1 − threshold) / arms. These scenario probabilities carry no error-rate guarantee.")
    st.info(note)
    a, b, c = st.columns(3)
    a.metric("Decision by cap", f"{result.looks[-1].decision_by_day:.1%}")
    b.metric("Mean days", f"{result.expected_days:.1f}")
    c.metric("Mean conversions at stop", f"{result.expected_conversions_at_stop:,.1f}")
    fig = go.Figure(go.Scatter(x=[sum(x.visitors) for x in result.looks],
                               y=[x.decision_by_day for x in result.looks], mode="lines+markers"))
    st.plotly_chart(fig.update_layout(xaxis_title="Cumulative visitors if continued", yaxis_title="Decision by look",
                                      yaxis_range=[0, 1], yaxis_tickformat=".0%"))
    st.caption("Visitors, conversions and posterior SD assume continuation to that look. Arrays follow traffic order. MC bounds are pointwise 95% intervals.")
    st.dataframe([asdict(x) for x in result.looks], hide_index=True)
    download(supplement("Planning", dict(baseline=baseline, uplift=uplift, minimum=minimum,
                        allocation=allocation, daily_traffic=traffic, days=days, prior=asdict(prior),
                        threshold=threshold, seed=seed, simulations=2000), asdict(result), note))


def decisions(analysis: BayesianAnalysis) -> None:
    st.title("Decision analysis")
    st.caption("B relative to A · Choose a meaningful absolute effect independently of the sidebar equivalence margin.")
    left, right = st.columns(2)
    minimum = left.number_input("Minimum effect (pp)", 0., 100., 1., key="lab_minimum_effect_pp") / 100
    visitors = right.number_input("Future visitors", 1, 10**9, 10000, key="lab_future_visitors")
    value = left.number_input("Value per conversion", 0., 1e9, 1., key="lab_value_per_conversion")
    cost = right.number_input("One-time cost of B", 0., 1e15, 0., key="lab_one_time_cost_of_b")
    u = utility(analysis, minimum, visitors, value, cost)
    st.subheader(u.action)
    st.caption("Equivalence takes priority. Otherwise a meaningful gain or harm must clear the sidebar threshold and agree with expected net value.")
    a, b, c = st.columns(3)
    a.metric("Mean uplift", f"{100*u.absolute:+.4g} pp")
    b.metric("Relative uplift¹", "Withheld" if u.relative_means is None else f"{u.relative_means:+.2%}")
    c.metric("Net gain from B", f"{u.incremental:,.2f}")
    st.caption(f"95% uplift interval [{100*analysis.difference.credible_lower:+.4g}, {100*analysis.difference.credible_upper:+.4g}] pp. "
               "¹ Ratio of posterior means minus one, withheld if A’s lower limit is below 0.01%.")
    rows = []
    for label, p in zip(("B higher", "Meaningful gain", "Meaningful harm", "Within ROPE"),
                        (analysis.probability_b_better, u.improvement, u.harm, analysis.probability_practical_equivalence)):
        lo, hi = mc_interval(p, analysis.inputs.mc_samples)
        rows.append(dict(event=label, probability=f"{p:.5%}", simulation_interval=f"{lo:.5%} – {hi:.5%}"))
    st.table([{"Event": row["event"], "Chance": row["probability"],
               "95% MC interval": row["simulation_interval"]} for row in rows])
    st.caption("Events may overlap. Intervals quantify Monte Carlo error at 95%.")
    st.subheader("Value of perfect information")
    st.write(f"Best expected utility today · **{u.preferred}**. Expected opportunity loss in value units "
             f"for A is **{u.loss_a:,.3g}** and for B is **{u.loss_b:,.3g}**. "
             f"EVPI is **{u.evpi:,.4g}** (MCSE {u.evpi_mcse:.3g}).")
    note = ("Assumes linear value, fixed traffic, stationary rates and cost only for B. EVPI averages "
            "the loss of the current utility optimum. Unseen tail losses may be positive even with zero MCSE. Outcomes are uncertain.")
    st.info(note)
    st.subheader("Value of a follow-up experiment")
    size = st.number_input("Additional visitors per arm", 0, 10**8, 500, key="lab_follow")
    info = sample_information(analysis, u, size)
    st.write(f"Gross EVSI **{info.expected_value:,.4g}** (MCSE {info.mcse:.3g}) · "
             f"Probability of switching **{info.switching_probability:.3%}**")
    follow_note = ("EVSI compares the optimal expected net value after a balanced follow-up with "
             "retaining today’s utility optimum. The deployment audience stays fixed. "
             "Trial costs, delay and trial-period outcomes are excluded. EVSI can exceed EVPI "
             "in finite simulation. Zero estimated value may reflect unseen switches.")
    st.caption(f"{info.simulations:,} predictive draws. " + follow_note)
    download(supplement("Utility", asdict(analysis.inputs),
                        asdict(u) | {"events": rows, "follow_up": asdict(info)}, note + " " + follow_note))


def prediction(analysis: BayesianAnalysis) -> None:
    st.title("Prediction & priors")
    which = st.radio("Variant", ["A", "B"], horizontal=True, key="lab_prediction_arm")
    arm = analysis.variant_a if which == "A" else analysis.variant_b
    prior = PosteriorParameters(analysis.inputs.prior_alpha, analysis.inputs.prior_beta)
    posterior = PosteriorParameters(arm.posterior_alpha, arm.posterior_beta)
    st.caption("The curves show the probability that the underlying conversion rate is at or below each x value.")
    st.plotly_chart(prior_plot(prior, posterior))
    left, right = st.columns(2)
    trials = left.number_input("Future visitors", 1, 100000, 500, key="lab_predict_visitors")
    target = right.number_input("Target conversions", 0, 100000, 60, key="lab_target_conversions")
    note = "Beta-binomial prediction includes uncertainty in the rate and sampling variation in new visitors. Rare masses may underflow."
    st.info(note)
    results = {}
    for label, params in (("Posterior predictive", posterior), ("Prior predictive", prior)):
        pred = predict(params, trials, target)
        results[label] = dict(mean=pred.mean, lower=pred.lower, upper=pred.upper, at_least=pred.at_least)
        st.subheader(label)
        st.write(f"Mean **{pred.mean:.3g}** conversions · 95% interval **{pred.lower}–{pred.upper}** · "
                 f"P(count ≥ {target}) **{pred.at_least:.6g}**")
        st.plotly_chart(predictive_plot(pred.pmf), key=label)
    download(supplement("Prediction", asdict(analysis.inputs) | dict(variant=which, trials=trials, target=target), results, note))


def sequential(inputs: AnalysisInputs) -> None:
    st.title("Sequential evidence")
    note = ("Sidebar data form the initial look. Add disjoint batches. The first action other than collecting "
            "more data is a possible stopping point. These Bayesian heuristics provide no sequential false-positive guarantee.")
    st.info(note)
    raw = st.text_area("One new batch per line · A visitors, A conversions, B visitors, B conversions", key="lab_batches")
    batches = [tuple(int(v) for v in line.split(",")) for line in raw.splitlines() if line.strip()]
    if any(len(batch) != 4 for batch in batches):
        raise ValueError("Provide four whole numbers per line.")
    history = latest("_history", evolution, inputs, batches)
    fig = go.Figure()
    for attr, name in (("superiority_b", "P(B > A)"), ("equivalence", "Within ROPE")):
        fig.add_scatter(x=[x.visitors for x in history], y=[getattr(x, attr) for x in history],
                        name=name, mode="lines+markers")
    fig.add_hline(y=inputs.confidence_threshold, line_dash="dot", line_color="#8B92A3")
    fig.update_layout(legend=dict(orientation="h", y=1.03, yanchor="bottom"),
                      margin=dict(t=62, b=60, l=55, r=20), height=375)
    fig.update_xaxes(tickformat=",d", dtick=1 if len(history) == 1 else None)
    fig.update_traces(cliponaxis=False)
    st.plotly_chart(fig.update_layout(xaxis_title="Total visitors", yaxis_tickformat=".0%", yaxis_range=[0,1]))
    rows = [asdict(x) for x in history]
    st.dataframe(rows, hide_index=True)
    download(supplement("Sequential", asdict(inputs) | dict(batches=batches), dict(looks=rows), note))
