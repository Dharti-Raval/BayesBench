"""Human-readable Markdown report generation for BayesBench.

The Markdown report is built only from the already-computed JSON report data.
It adds no statistical calculations and no dependencies, so both downloads
always describe the same analysis, inputs, and timestamp.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _esc(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _pct(value: float, digits: int = 2) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def _pp(value: float) -> str:
    points = float(value) * 100.0
    if abs(points) < 5e-9:
        points = 0.0
    if points == 0.0:
        return "0.00 pp"
    if abs(points) < 0.0001:
        return f"{points:.2e} pp"
    if abs(points) < 0.01:
        return f"{points:.4f} pp"
    return f"{points:.2f} pp"


def _signed_pp(value: float) -> str:
    points = float(value) * 100.0
    if abs(points) < 5e-9:
        points = 0.0
    if points == 0.0:
        return "+0.00 pp"
    if abs(points) < 0.0001:
        return f"{points:+.2e} pp"
    if abs(points) < 0.01:
        return f"{points:+.4f} pp"
    return f"{points:+.2f} pp"


def _confidence(value: float) -> str:
    text = f"{float(value) * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _margin_pp(value: float) -> str:
    text = f"{float(value) * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text} pp"


def _interval_pp(lower: float, upper: float) -> str:
    def signed(point_value: float) -> str:
        points = float(point_value) * 100.0
        if abs(points) < 5e-9:
            points = 0.0
        if points == 0.0:
            return "+0.00"
        if abs(points) < 0.0001:
            return f"{points:+.2e}"
        if abs(points) < 0.01:
            return f"{points:+.4f}"
        return f"{points:+.2f}"

    return f"[{signed(lower)}, {signed(upper)}] pp"


def _bullets(items: Sequence[Any], empty: str = "None recorded.") -> list[str]:
    lines = [f"- {_esc(item)}" for item in items if str(item).strip()]
    if not lines:
        lines = [f"- {empty}"]
    return lines


def _posterior_table(report: Mapping[str, Any]) -> list[str]:
    posterior_a = report["posteriors"]["A"]
    posterior_b = report["posteriors"]["B"]
    ci_a = posterior_a["credible_interval"]
    ci_b = posterior_b["credible_interval"]
    rows = [
        ("Observed conversion rate", _pct(posterior_a["observed_conversion_rate"]), _pct(posterior_b["observed_conversion_rate"])),
        (
            "Posterior distribution",
            f"Beta({posterior_a['alpha']:g}, {posterior_a['beta']:g})",
            f"Beta({posterior_b['alpha']:g}, {posterior_b['beta']:g})",
        ),
        ("Posterior mean", _pct(posterior_a["posterior_mean"]), _pct(posterior_b["posterior_mean"])),
        ("Posterior median", _pct(posterior_a["posterior_median"]), _pct(posterior_b["posterior_median"])),
        ("Posterior standard deviation", _pp(posterior_a["posterior_sd"]), _pp(posterior_b["posterior_sd"])),
        (
            f"{ci_a['level'] * 100:g}% equal-tailed credible interval",
            f"{_pct(ci_a['lower'])} – {_pct(ci_a['upper'])}",
            f"{_pct(ci_b['lower'])} – {_pct(ci_b['upper'])}",
        ),
    ]
    lines = [
        "| Metric | Variant A | Variant B |",
        "|---|---|---|",
    ]
    lines.extend(f"| {_esc(label)} | {_esc(value_a)} | {_esc(value_b)} |" for label, value_a, value_b in rows)
    return lines


def _recommendation_section(report: Mapping[str, Any]) -> list[str]:
    recommendation = report["recommendation"]
    inputs = report["inputs"]
    margin = inputs["decision"]["practical_equivalence_threshold"]
    lines = [
        "## Recommendation",
        "",
        f"### {_esc(recommendation['title'])}",
        "",
        _esc(recommendation["summary"]),
        "",
        f"- **Action code:** `{_esc(recommendation['action'])}`",
        f"- **Recommended variant:** {_esc(recommendation['recommended_variant'] or 'None')}",
        f"- **P(B better than A):** {_pct(recommendation['probability_of_superiority']['b_better_than_a'])}",
        f"- **P(A better than B):** {_pct(recommendation['probability_of_superiority']['a_better_than_b'])}",
        f"- **Exact tie probability:** {_pct(recommendation['probability_of_superiority']['exact_tie'])}",
        f"- **Expected regret if choosing A:** {_pp(recommendation['expected_regret_if_choose_a'])}",
        f"- **Expected regret if choosing B:** {_pp(recommendation['expected_regret_if_choose_b'])}",
        f"- **Practical-equivalence margin:** ±{_pp(margin)}",
        "",
        "### Statistical justification",
        "",
        *_bullets(recommendation.get("statistical_justification", [])),
        "",
        "### Uncertainty considerations",
        "",
        *_bullets(recommendation.get("uncertainty_considerations", [])),
        "",
        "### Model assumptions",
        "",
        *_bullets(recommendation.get("model_assumptions", [])),
        "",
        "### What could change this conclusion",
        "",
        *_bullets(recommendation.get("what_could_change", [])),
        "",
    ]
    return lines


def _inputs_section(report: Mapping[str, Any]) -> list[str]:
    inputs = report["inputs"]
    variant_a = inputs["variant_a"]
    variant_b = inputs["variant_b"]
    decision = inputs["decision"]
    simulation = inputs["simulation"]
    prior = inputs["prior"]
    lines = [
        "## Experiment inputs",
        "",
        "| Input | Variant A | Variant B |",
        "|---|---:|---:|",
        f"| Visitors | {variant_a['visitors']:,} | {variant_b['visitors']:,} |",
        f"| Conversions | {variant_a['conversions']:,} | {variant_b['conversions']:,} |",
        f"| Non-conversions | {variant_a['non_conversions']:,} | {variant_b['non_conversions']:,} |",
        "",
        f"- **Prior:** Beta({prior['alpha']:g}, {prior['beta']:g}) shared by both variants",
        f"- **Decision confidence threshold:** {_confidence(decision['confidence_threshold'])} (decision heuristic, not an error-rate promise)",
        f"- **Practical-equivalence margin:** ±{_pp(decision['practical_equivalence_threshold'])} "
        f"({decision['practical_equivalence_threshold_percentage_points']:g} percentage points, inclusive)",
        f"- **Monte Carlo samples per variant:** {simulation['monte_carlo_samples_per_variant']:,}",
        f"- **Random seed:** {simulation['random_seed']}",
        "",
    ]
    return lines


def _metrics_section(report: Mapping[str, Any]) -> list[str]:
    metrics = report["metrics"]
    difference = metrics["difference_b_minus_a"]
    interval = difference["credible_interval"]
    margin = report["inputs"]["decision"]["practical_equivalence_threshold"]
    lines = [
        "## Decision metrics",
        "",
        f"- **P(B better than A):** {_pct(metrics['probability_b_better_than_a'])}",
        f"- **P(A better than B):** {_pct(metrics['probability_a_better_than_b'])}",
        f"- **P(exact tie):** {_pct(metrics['probability_exact_tie'])} (counted separately; the three probabilities sum to 1)",
        f"- **P(practical equivalence):** {_pct(metrics['probability_practical_equivalence'])} "
        f"for |pB − pA| ≤ {_pp(margin)} (inclusive)",
        f"- **Expected regret if choosing A:** {_pp(metrics['expected_regret_choose_a'])}",
        f"- **Expected regret if choosing B:** {_pp(metrics['expected_regret_choose_b'])}",
        f"- **Difference (pB − pA):** mean {_signed_pp(difference['mean'])}, "
        f"median {_signed_pp(difference['median'])}, SD {_pp(difference['sd'])}",
        f"- **{interval['level'] * 100:g}% credible interval for pB − pA:** "
        f"{_interval_pp(interval['lower'], interval['upper'])}",
        "",
    ]
    return lines


def _diagnostics_section(report: Mapping[str, Any]) -> list[str]:
    diagnostics = report.get("monte_carlo_diagnostics", {})
    lines = ["## Monte Carlo diagnostics", ""]
    if not diagnostics.get("available", False):
        lines.extend(
            [
                _esc(diagnostics.get("note", "Diagnostics were not available.")),
                "",
            ]
        )
        return lines

    se = diagnostics["standard_errors"]
    numerical = diagnostics["numerical_cross_check"]
    lines.extend(
        [
            "Monte Carlo standard errors measure numerical simulation error only. "
            "They are not Bayesian posterior uncertainty.",
            "",
            "| Estimate | Monte Carlo standard error |",
            "|---|---:|",
            f"| P(B better than A) | ±{_pp(se['probability_b_better_than_a'])} |",
            f"| P(A better than B) | ±{_pp(se['probability_a_better_than_b'])} |",
            f"| P(exact tie) | ±{_pp(se['probability_exact_tie'])} |",
            f"| P(practical equivalence) | ±{_pp(se['probability_practical_equivalence'])} |",
            f"| Expected regret if choosing A | ±{_pp(se['expected_regret_choose_a'])} |",
            f"| Expected regret if choosing B | ±{_pp(se['expected_regret_choose_b'])} |",
            f"| Difference mean (pB − pA) | ±{_pp(se['difference_mean'])} |",
            "",
            "### Independent numerical cross-check",
            "",
            f"- **Reliable:** {'yes' if numerical['reliable'] else 'no'}",
            f"- **Method:** {_esc(numerical['method'])}",
        ]
    )
    if numerical.get("probability_b_better_than_a") is not None:
        lines.append(
            f"- **Quadrature P(B better than A):** "
            f"{_pct(numerical['probability_b_better_than_a'], 3)}"
        )
    if numerical.get("probability_a_better_than_b") is not None:
        lines.append(
            f"- **Quadrature P(A better than B):** "
            f"{_pct(numerical['probability_a_better_than_b'], 3)}"
        )
    if numerical.get("complement_sum") is not None:
        lines.append(
            f"- **Complement sum:** {numerical['complement_sum']:.12f}"
        )
    if numerical.get("estimated_abs_error") is not None:
        lines.append(
            f"- **Estimated absolute integration error:** "
            f"{numerical['estimated_abs_error']:.3e}"
        )
    if numerical.get("monte_carlo_minus_numerical") is not None:
        difference_text = _pp(numerical["monte_carlo_minus_numerical"])
        z_score = numerical.get("monte_carlo_minus_numerical_in_mcse")
        z_text = f" ({z_score:+.2f} MCSE)" if z_score is not None else ""
        lines.append(
            f"- **Monte Carlo minus numerical P(B > A):** {difference_text}{z_text}"
        )
    lines.extend(
        [
            f"- **Note:** {_esc(numerical.get('note', ''))}",
            "",
            _esc(diagnostics.get("interpretation", "")),
            "",
        ]
    )
    return lines


def _prior_sensitivity_section(report: Mapping[str, Any]) -> list[str]:
    sensitivity = report.get("prior_sensitivity", {})
    lines = ["## Prior sensitivity analysis", ""]
    if not sensitivity.get("enabled", False):
        lines.extend([_esc(sensitivity.get("note", "Not run.")), ""])
        return lines

    lines.extend(
        [
            f"**Classification:** {_esc(sensitivity['classification_label'])} "
            f"(`{_esc(sensitivity['classification'])}`)",
            "",
            _esc(sensitivity["explanation"]),
            "",
            f"**Criteria:** {_esc(sensitivity['criteria'])}",
            "",
        ]
    )
    if sensitivity.get("duplicate_priors_present"):
        lines.extend(
            [
                "Your selected prior matches one of the reference priors, so two rows "
                "show the same distribution. The classification counts each distinct "
                "prior once.",
                "",
            ]
        )
    lines.extend(
        [
            "| Prior | Posterior A | Posterior B | Mean A (95% CI) | Mean B (95% CI) | P(B > A) | P(A > B) | P(practical equivalence) | Regret if A | Regret if B | Decision |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for scenario in sensitivity["scenarios"]:
        posterior_a = scenario["posteriors"]["A"]
        posterior_b = scenario["posteriors"]["B"]
        ci_a = posterior_a["credible_interval"]
        ci_b = posterior_b["credible_interval"]
        metrics = scenario["metrics"]
        decision_text = scenario["recommendation"]["title"]
        if scenario.get("is_main_analysis"):
            decision_text += " (main analysis)"
        prior_text = scenario["display_name"]
        if scenario.get("is_user_prior"):
            prior_text += " — main prior"
        lines.append(
            "| "
            + " | ".join(
                [
                    _esc(prior_text),
                    f"Beta({posterior_a['alpha']:g}, {posterior_a['beta']:g})",
                    f"Beta({posterior_b['alpha']:g}, {posterior_b['beta']:g})",
                    f"{_pct(posterior_a['posterior_mean'])} ({_pct(ci_a['lower'])}–{_pct(ci_a['upper'])})",
                    f"{_pct(posterior_b['posterior_mean'])} ({_pct(ci_b['lower'])}–{_pct(ci_b['upper'])})",
                    _pct(metrics["probability_b_better_than_a"]),
                    _pct(metrics["probability_a_better_than_b"]),
                    _pct(metrics["probability_practical_equivalence"]),
                    _pp(metrics["expected_regret_choose_a"]),
                    _pp(metrics["expected_regret_choose_b"]),
                    _esc(decision_text),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            _esc(sensitivity.get("main_analysis_prior", "")),
            "",
        ]
    )
    return lines


def _decision_robustness_section(report: Mapping[str, Any]) -> list[str]:
    robustness = report.get("decision_robustness", {})
    lines = ["## Decision robustness analysis", ""]
    if not robustness.get("enabled", False):
        lines.extend([_esc(robustness.get("note", "Not run.")), ""])
        return lines

    current = robustness["current_setting"]
    lines.extend(
        [
            f"- **Current setting:** confidence {_confidence(current['confidence_threshold'])}, "
            f"margin ±{_margin_pp(current['practical_equivalence_margin'])} → "
            f"{_esc(current['title'])}",
            f"- **Tested settings:** {robustness['tested_settings']}",
            f"- **Settings returning the current action:** {robustness['agreement_count']} "
            f"of {robustness['tested_settings']} "
            f"({_pct(robustness['agreement_share'], 1)})",
            f"- **Unchanged across tested settings:** {'yes' if robustness['is_stable'] else 'no'}",
            "",
            _esc(robustness["explanation"]),
            "",
            _esc(robustness["note"]),
            "",
        ]
    )

    margins = robustness["practical_equivalence_margins"]
    header = "| Confidence threshold | " + " | ".join(
        f"Margin ±{_margin_pp(margin)}" for margin in margins
    ) + " |"
    separator = "|---|" + "|".join("---" for _ in margins) + "|"
    lines.extend([header, separator])
    for row in robustness["matrix"]:
        cells: list[str] = []
        for cell in row["cells"]:
            title = cell["title"]
            if cell.get("is_current"):
                title += " **(current)**"
            cells.append(_esc(title))
        lines.append(
            f"| {_confidence(row['confidence_threshold'])} | " + " | ".join(cells) + " |"
        )
    lines.append("")
    return lines


def build_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a completed JSON report dictionary as a readable Markdown document."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping produced by build_report.")

    application = report.get("application", {})
    app_name = application.get("name", "BayesBench")
    app_version = application.get("version", "")
    description = application.get("description", "Bayesian A/B Testing Engine")
    lines: list[str] = [
        f"# {_esc(app_name)} Analysis Report",
        "",
        f"- **Generated (UTC):** {_esc(report.get('timestamp', ''))}",
        f"- **Application:** {_esc(app_name)} {_esc(app_version)} — {_esc(description)}",
        f"- **Report schema:** {_esc(report.get('report_version', ''))}",
        "",
    ]
    lines.extend(_recommendation_section(report))
    lines.extend(_inputs_section(report))
    lines.extend(["## Prior and posterior results", "", *_posterior_table(report), ""])
    lines.extend(_metrics_section(report))
    lines.extend(_diagnostics_section(report))
    diag = report.get("monte_carlo_diagnostics", {})
    for label, (lo, hi) in diag.get("mc_intervals", {}).items():
        lines.append(f"- {label} 95% simulation interval [{lo:.6%}, {hi:.6%}]")
    lines.extend(f"- Warning: {warning}" for warning in diag.get("warnings", []))
    lines.append("")
    lines.extend(_prior_sensitivity_section(report))
    lines.extend(_decision_robustness_section(report))
    lines.extend(
        [
            "---",
            "",
            "Posterior probabilities are model-based evidence under the Beta-Binomial "
            "model and the stated prior; they are not proof. Credible intervals "
            "describe posterior uncertainty about the conversion rates, while Monte "
            "Carlo standard errors describe numerical approximation error from finite "
            "simulation draws. Decision thresholds are heuristics, not error-rate "
            "promises.",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def export_report_markdown(report: Mapping[str, Any]) -> str:
    """Serialize a report mapping as Markdown with a trailing newline."""

    return build_markdown_report(report)
