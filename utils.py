"""Input validation, JSON report export, and shared constants for BayesBench."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from numbers import Integral, Real
from typing import Any

from bayes_engine import NUMERICAL_INTEGRATION_METHOD, AnalysisInputs, BayesianAnalysis
from decision_engine import ACTION_TITLES, Recommendation
from experiments import mc_interval
from robustness import DecisionRobustnessResult
from sensitivity import PriorSensitivityResult, prior_display_name

APP_NAME = "BayesBench"
APP_DESCRIPTION = "Bayesian A/B Testing Engine"
APP_VERSION = "3.0.0"
REPORT_VERSION = "2.0"

# --- Public limits and defaults ------------------------------------------------

MIN_MC_SAMPLES = 100_000
MAX_MC_SAMPLES = 2_000_000
DEFAULT_MC_SAMPLES = 200_000

MAX_VISITORS = 1_000_000_000
MIN_PRIOR_PARAMETER = 0.05
MAX_PRIOR_PARAMETER = 1_000_000.0
MAX_SEED = 2**32 - 1

MIN_CONFIDENCE_EXCLUSIVE = 0.5
DEFAULT_CONFIDENCE = 0.95
DEFAULT_ROPE = 0.01
DEFAULT_PRIOR_ALPHA = 1.0
DEFAULT_PRIOR_BETA = 1.0
DEFAULT_SEED = 42

# Sample data used by the "Load example" button and the initial dashboard view.
EXAMPLE_INPUTS: dict[str, Any] = {
    "visitors_a": 1_250,
    "conversions_a": 140,
    "visitors_b": 1_230,
    "conversions_b": 185,
    "prior_alpha": DEFAULT_PRIOR_ALPHA,
    "prior_beta": DEFAULT_PRIOR_BETA,
    "mc_samples": DEFAULT_MC_SAMPLES,
    "confidence_threshold": DEFAULT_CONFIDENCE,
    "rope_threshold": DEFAULT_ROPE,
    "seed": DEFAULT_SEED,
}

_OPTIONAL_DEFAULTS: dict[str, Any] = {
    "prior_alpha": DEFAULT_PRIOR_ALPHA,
    "prior_beta": DEFAULT_PRIOR_BETA,
    "mc_samples": DEFAULT_MC_SAMPLES,
    "confidence_threshold": DEFAULT_CONFIDENCE,
    "rope_threshold": DEFAULT_ROPE,
    "seed": DEFAULT_SEED,
}


class ValidationError(ValueError):
    """Raised when one or more inputs are missing or statistically invalid."""

    def __init__(self, errors: str | list[str] | tuple[str, ...]) -> None:
        if isinstance(errors, str):
            messages = [errors]
        else:
            messages = [str(message) for message in errors]
        if not messages:
            messages = ["Invalid input."]
        self.errors: tuple[str, ...] = tuple(messages)
        super().__init__(" ".join(self.errors))


# --- Validation helpers --------------------------------------------------------


def _is_whole_number(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _value_for(raw: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """Return a present value, or the default when the key is absent."""

    if key not in raw:
        return default
    return raw[key]


def _validate_variant(
    raw: Mapping[str, Any],
    suffix: str,
    label: str,
    errors: list[str],
) -> tuple[int | None, int | None]:
    visitors_key = f"visitors_{suffix}"
    conversions_key = f"conversions_{suffix}"

    visitors: int | None = None
    visitors_raw = _value_for(raw, visitors_key)
    if visitors_raw is None:
        errors.append(f"Enter a value for {label} visitors.")
    elif not _is_whole_number(visitors_raw):
        errors.append(f"{label} visitors must be a whole number.")
    else:
        visitors = int(visitors_raw)
        if visitors < 1 or visitors > MAX_VISITORS:
            errors.append(
                f"{label} visitors must be between 1 and {MAX_VISITORS:,}. "
                "Zero or negative visitor counts are not valid."
            )
            visitors = None

    conversions: int | None = None
    conversions_raw = _value_for(raw, conversions_key)
    if conversions_raw is None:
        errors.append(f"Enter a value for {label} conversions.")
    elif not _is_whole_number(conversions_raw):
        errors.append(f"{label} conversions must be a whole number.")
    else:
        conversions = int(conversions_raw)
        if conversions < 0:
            errors.append(f"{label} conversions cannot be negative.")
            conversions = None
        elif conversions > MAX_VISITORS:
            errors.append(
                f"{label} conversions must be at most {MAX_VISITORS:,}."
            )
            conversions = None
        elif visitors is not None and conversions > visitors:
            errors.append(
                f"{label} conversions ({conversions:,}) cannot be greater than "
                f"visitors ({visitors:,})."
            )
            conversions = None

    return visitors, conversions


def _validate_optional_float(
    raw: Mapping[str, Any],
    key: str,
    label: str,
    errors: list[str],
    *,
    requirement: str,
    is_valid: Any,
) -> float | None:
    value = _value_for(raw, key, _OPTIONAL_DEFAULTS[key])
    if value is None:
        errors.append(f"Enter a value for {label}.")
        return None
    if not _is_number(value):
        errors.append(f"{label} must be a number.")
        return None
    number = float(value)
    if not math.isfinite(number):
        errors.append(f"{label} must be a finite number.")
        return None
    if not is_valid(number):
        errors.append(requirement)
        return None
    return number


def _validate_optional_int(
    raw: Mapping[str, Any],
    key: str,
    label: str,
    errors: list[str],
    *,
    minimum: int,
    maximum: int,
) -> int | None:
    value = _value_for(raw, key, _OPTIONAL_DEFAULTS[key])
    if value is None:
        errors.append(f"Enter a value for {label}.")
        return None
    if not _is_whole_number(value):
        errors.append(f"{label} must be a whole number.")
        return None
    number = int(value)
    if number < minimum or number > maximum:
        errors.append(
            f"{label} must be a whole number between {minimum:,} and {maximum:,}."
        )
        return None
    return number


def validate_inputs(raw: Mapping[str, Any]) -> AnalysisInputs:
    """Validate raw inputs and return a normalized ``AnalysisInputs`` object.

    Raises ``ValidationError`` with every problem found. No invalid value is
    silently replaced or coerced.
    """

    if not isinstance(raw, Mapping):
        raise ValidationError(
            "Inputs must be supplied as a mapping of field names to values."
        )

    errors: list[str] = []

    visitors_a, conversions_a = _validate_variant(raw, "a", "Variant A", errors)
    visitors_b, conversions_b = _validate_variant(raw, "b", "Variant B", errors)

    prior_alpha = _validate_optional_float(
        raw,
        "prior_alpha",
        "Prior alpha",
        errors,
        requirement=(
            f"Prior alpha must be between {MIN_PRIOR_PARAMETER:g} and "
            f"{MAX_PRIOR_PARAMETER:,.0f}."
        ),
        is_valid=lambda value: (
            MIN_PRIOR_PARAMETER <= value <= MAX_PRIOR_PARAMETER
        ),
    )
    prior_beta = _validate_optional_float(
        raw,
        "prior_beta",
        "Prior beta",
        errors,
        requirement=(
            f"Prior beta must be between {MIN_PRIOR_PARAMETER:g} and "
            f"{MAX_PRIOR_PARAMETER:,.0f}."
        ),
        is_valid=lambda value: (
            MIN_PRIOR_PARAMETER <= value <= MAX_PRIOR_PARAMETER
        ),
    )

    mc_samples = _validate_optional_int(
        raw,
        "mc_samples",
        "Monte Carlo sample count",
        errors,
        minimum=MIN_MC_SAMPLES,
        maximum=MAX_MC_SAMPLES,
    )
    seed = _validate_optional_int(
        raw,
        "seed",
        "Random seed",
        errors,
        minimum=0,
        maximum=MAX_SEED,
    )

    confidence_threshold = _validate_optional_float(
        raw,
        "confidence_threshold",
        "Decision confidence threshold",
        errors,
        requirement=(
            "Decision confidence threshold must be greater than 0.50 and less "
            "than 1.00."
        ),
        is_valid=lambda value: MIN_CONFIDENCE_EXCLUSIVE < value < 1.0,
    )
    rope_threshold = _validate_optional_float(
        raw,
        "rope_threshold",
        "Practical-equivalence threshold",
        errors,
        requirement=(
            "Practical-equivalence threshold must be at least 0 and less than "
            "1.00 (for example, 0.01 means ±1 percentage point)."
        ),
        is_valid=lambda value: 0.0 <= value < 1.0,
    )

    if errors:
        raise ValidationError(errors)

    # All values are present and valid when no errors were collected.
    assert visitors_a is not None and conversions_a is not None
    assert visitors_b is not None and conversions_b is not None
    assert prior_alpha is not None and prior_beta is not None
    assert mc_samples is not None and seed is not None
    assert confidence_threshold is not None and rope_threshold is not None

    return AnalysisInputs(
        visitors_a=visitors_a,
        conversions_a=conversions_a,
        visitors_b=visitors_b,
        conversions_b=conversions_b,
        prior_alpha=prior_alpha,
        prior_beta=prior_beta,
        mc_samples=mc_samples,
        confidence_threshold=confidence_threshold,
        rope_threshold=rope_threshold,
        seed=seed,
    )


# --- Report export -------------------------------------------------------------


def _utc_timestamp(value: datetime | None = None) -> str:
    if value is None:
        moment = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        moment = moment.astimezone(timezone.utc)
    else:
        raise TypeError("generated_at must be a datetime or None.")
    return moment.isoformat(timespec="seconds").replace("+00:00", "Z")


def _rounded(value: float, digits: int = 10) -> float:
    """Round only for report readability while keeping high precision."""

    return float(value) if abs(value) < 1e-5 or abs(1 - value) < 1e-5 else float(round(float(value), digits))


def _rounded_optional(value: float | None, digits: int = 10) -> float | None:
    if value is None:
        return None
    return _rounded(value, digits)


def _posterior_report(analysis: BayesianAnalysis, variant: str) -> dict[str, Any]:
    result = analysis.variant_a if variant == "A" else analysis.variant_b
    return {
        "distribution": "Beta",
        "alpha": _rounded(result.posterior_alpha),
        "beta": _rounded(result.posterior_beta),
        "observed_conversion_rate": _rounded(result.observed_rate),
        "posterior_mean": _rounded(result.posterior_mean),
        "posterior_median": _rounded(result.posterior_median),
        "posterior_sd": _rounded(result.posterior_sd),
        "credible_interval": {
            "level": analysis.credible_level,
            "lower": _rounded(result.credible_lower),
            "upper": _rounded(result.credible_upper),
        },
    }


def _leading_variant(analysis: BayesianAnalysis) -> str:
    if analysis.probability_b_better > analysis.probability_a_better:
        return "B"
    return "A" if analysis.probability_a_better > analysis.probability_b_better else "Tie"


def _recommended_variant(action: str) -> str | None:
    if action == "choose_a":
        return "A"
    if action == "choose_b":
        return "B"
    return None


def _metrics_report(analysis: BayesianAnalysis) -> dict[str, Any]:
    """Build the 1.x-compatible metrics block used by main and scenario reports."""

    return {
        "probability_b_better_than_a": _rounded(analysis.probability_b_better),
        "probability_a_better_than_b": _rounded(analysis.probability_a_better),
        "probability_exact_tie": _rounded(analysis.probability_equal),
        "probability_practical_equivalence": _rounded(
            analysis.probability_practical_equivalence
        ),
        "expected_regret_choose_a": _rounded(analysis.expected_regret_a),
        "expected_regret_choose_b": _rounded(analysis.expected_regret_b),
        "difference_b_minus_a": {
            "mean": _rounded(analysis.difference.mean),
            "median": _rounded(analysis.difference.median),
            "sd": _rounded(analysis.difference.sd),
            "credible_interval": {
                "level": analysis.credible_level,
                "lower": _rounded(analysis.difference.credible_lower),
                "upper": _rounded(analysis.difference.credible_upper),
            },
        },
    }


def _recommendation_report(
    analysis: BayesianAnalysis, recommendation: Recommendation
) -> dict[str, Any]:
    leader = _leading_variant(analysis)
    leader_probability = (
        analysis.probability_b_better
        if leader == "B"
        else analysis.probability_a_better
    )
    recommended_variant = _recommended_variant(recommendation.action)
    regret_recommended = None
    if recommended_variant == "A":
        regret_recommended = _rounded(analysis.expected_regret_a)
    elif recommended_variant == "B":
        regret_recommended = _rounded(analysis.expected_regret_b)
    inputs = analysis.inputs

    return {
        "action": recommendation.action,
        "title": recommendation.title,
        "summary": recommendation.summary,
        "statistical_justification": list(recommendation.justification),
        "uncertainty_considerations": list(recommendation.uncertainty_notes),
        "model_assumptions": list(recommendation.model_assumptions),
        "what_could_change": list(recommendation.what_could_change),
        "recommended_variant": recommended_variant,
        "leading_variant": leader,
        "leading_variant_probability_of_superiority": _rounded(leader_probability),
        "probability_of_superiority": {
            "b_better_than_a": _rounded(analysis.probability_b_better),
            "a_better_than_b": _rounded(analysis.probability_a_better),
            "exact_tie": _rounded(analysis.probability_equal),
        },
        "expected_regret_if_choose_a": _rounded(analysis.expected_regret_a),
        "expected_regret_if_choose_b": _rounded(analysis.expected_regret_b),
        "expected_regret_if_recommended_action": regret_recommended,
        "decision_confidence_threshold": float(inputs.confidence_threshold),
        "practical_equivalence_threshold": float(inputs.rope_threshold),
    }


def _monte_carlo_diagnostics_report(analysis: BayesianAnalysis) -> dict[str, Any]:
    diagnostics = analysis.diagnostics
    if diagnostics is None:
        return {
            "available": False,
            "note": "Monte Carlo diagnostics were not attached to this analysis.",
        }

    numerical = diagnostics.numerical_check
    mc_minus_numerical = None
    mc_minus_numerical_in_mcse = None
    if numerical.reliable and numerical.probability_b_better is not None:
        mc_minus_numerical = (
            analysis.probability_b_better - numerical.probability_b_better
        )
        if diagnostics.se_probability_b_better > 0.0:
            mc_minus_numerical_in_mcse = (
                mc_minus_numerical / diagnostics.se_probability_b_better
            )

    intervals = {label: list(mc_interval(probability, diagnostics.samples_per_variant))
                 for label, probability in (("B higher", analysis.probability_b_better),
                                             ("A higher", analysis.probability_a_better),
                                             ("ROPE", analysis.probability_practical_equivalence))}
    warnings = []
    if any(low == 0 or high == 1 for low, high in intervals.values()):
        warnings.append("A simulation estimate reached zero or one. Unseen events remain possible.")
    if any(low <= analysis.inputs.confidence_threshold <= high for low, high in intervals.values()):
        warnings.append("Simulation uncertainty overlaps a decision threshold. Repeat with more draws.")
    if analysis.probability_equal:
        warnings.append("Exact numerical ties detected. Continuous independent Beta rates have zero tie probability.")
    if not numerical.reliable:
        warnings.append(numerical.note)
    elif abs(mc_minus_numerical or 0) > max(1e-5, 4 * diagnostics.se_probability_b_better):
        warnings.append("Monte Carlo and quadrature differ unusually. Inspect tails and simulation size.")
    if any(v.credible_lower == 0 or v.credible_upper == 1 for v in (analysis.variant_a, analysis.variant_b)):
        warnings.append("A posterior quantile reached machine precision at a boundary.")
    return {
        "available": True,
        "mc_intervals": intervals,
        "warnings": warnings,
        "samples_per_variant": diagnostics.samples_per_variant,
        "standard_errors": {
            "probability_b_better_than_a": _rounded(
                diagnostics.se_probability_b_better, 12
            ),
            "probability_a_better_than_b": _rounded(
                diagnostics.se_probability_a_better, 12
            ),
            "probability_exact_tie": _rounded(
                diagnostics.se_probability_equal, 12
            ),
            "probability_practical_equivalence": _rounded(
                diagnostics.se_probability_practical_equivalence, 12
            ),
            "expected_regret_choose_a": _rounded(
                diagnostics.se_expected_regret_a, 12
            ),
            "expected_regret_choose_b": _rounded(
                diagnostics.se_expected_regret_b, 12
            ),
            "difference_mean": _rounded(diagnostics.se_difference_mean, 12),
        },
        "standard_error_methods": {
            "probability": "Wald MCSE = sqrt(p_hat * (1 - p_hat) / N)",
            "expected_regret": (
                "Sample standard deviation of max(pB - pA, 0) or "
                "max(pA - pB, 0) draws, divided by sqrt(N)"
            ),
            "difference_mean": (
                "Sample standard deviation of pB - pA draws divided by sqrt(N)"
            ),
        },
        "numerical_cross_check": {
            "method": numerical.method,
            "reliable": numerical.reliable,
            "probability_b_better_than_a": _rounded_optional(
                numerical.probability_b_better
            ),
            "probability_a_better_than_b": _rounded_optional(
                numerical.probability_a_better
            ),
            "complement_sum": _rounded_optional(numerical.complement_sum, 12),
            "estimated_abs_error": _rounded_optional(
                numerical.estimated_abs_error, 12
            ),
            "monte_carlo_minus_numerical": _rounded_optional(
                mc_minus_numerical, 12
            ),
            "monte_carlo_minus_numerical_in_mcse": _rounded_optional(
                mc_minus_numerical_in_mcse, 4
            ),
            "note": numerical.note,
        },
        "interpretation": (
            "Monte Carlo standard errors measure numerical simulation error from "
            "finite posterior draws. They are not Bayesian posterior uncertainty and "
            "do not describe uncertainty about the true conversion rates. Increasing "
            "the number of draws can reduce MCSE without changing the posterior "
            "credible intervals. When an estimate is exactly 0 or 1, the Wald "
            "probability MCSE formula returns 0."
        ),
    }


def _prior_sensitivity_report(result: PriorSensitivityResult) -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []
    for scenario in result.scenarios:
        spec = scenario.spec
        scenarios.append(
            {
                "key": spec.key,
                "label": spec.label,
                "display_name": prior_display_name(spec),
                "prior": {
                    "distribution": "Beta",
                    "alpha": float(spec.alpha),
                    "beta": float(spec.beta),
                },
                "is_user_prior": spec.is_user_prior,
                "is_main_analysis": spec.is_user_prior,
                "posteriors": {
                    "A": _posterior_report(scenario.analysis, "A"),
                    "B": _posterior_report(scenario.analysis, "B"),
                },
                "metrics": _metrics_report(scenario.analysis),
                "recommendation": {
                    "action": scenario.recommendation.action,
                    "title": scenario.recommendation.title,
                    "summary": scenario.recommendation.summary,
                },
            }
        )

    return {
        "enabled": True,
        "classification": result.classification,
        "classification_label": result.classification_label,
        "criteria": result.criteria,
        "explanation": result.explanation,
        "main_action": result.main_action,
        "main_action_title": ACTION_TITLES[result.main_action],
        "unique_prior_count": result.unique_prior_count,
        "recommendation_agreement_count": result.agreement_count,
        "direction_stable": result.direction_stable,
        "duplicate_priors_present": result.duplicate_priors_present,
        "probability_b_better_range": {
            "min": _rounded(result.probability_b_better_min),
            "max": _rounded(result.probability_b_better_max),
        },
        "probability_a_better_range": {
            "min": _rounded(result.probability_a_better_min),
            "max": _rounded(result.probability_a_better_max),
        },
        "main_analysis_prior": (
            "The main analysis uses the user-selected prior. Reference priors are "
            "comparison scenarios only."
        ),
        "scenarios": scenarios,
    }


def _decision_robustness_report(result: DecisionRobustnessResult) -> dict[str, Any]:
    matrix: list[dict[str, Any]] = []
    for row in result.rows:
        matrix.append(
            {
                "confidence_threshold": row.confidence_threshold,
                "cells": [
                    {
                        "margin": _rounded(cell.margin, 12),
                        "margin_percentage_points": _rounded(
                            cell.margin * 100.0, 10
                        ),
                        "probability_practical_equivalence": _rounded(
                            cell.probability_practical_equivalence
                        ),
                        "action": cell.action,
                        "title": cell.title,
                        "is_current": cell.is_current,
                    }
                    for cell in row.cells
                ],
            }
        )

    return {
        "enabled": True,
        "confidence_thresholds": [float(value) for value in result.thresholds],
        "practical_equivalence_margins": [
            _rounded(value, 12) for value in result.margins
        ],
        "practical_equivalence_margins_percentage_points": [
            _rounded(value * 100.0, 10) for value in result.margins
        ],
        "current_setting": {
            "confidence_threshold": float(result.current_confidence_threshold),
            "practical_equivalence_margin": _rounded(result.current_margin, 12),
            "practical_equivalence_margin_percentage_points": _rounded(
                result.current_margin * 100.0, 10
            ),
            "action": result.current_action,
            "title": result.current_title,
        },
        "tested_settings": result.tested_settings,
        "agreement_count": result.agreement_count,
        "agreement_share": _rounded(result.agreement_share, 12),
        "is_stable": result.is_stable,
        "explanation": result.explanation,
        "note": result.note,
        "matrix": matrix,
    }


def build_report(
    analysis: BayesianAnalysis,
    recommendation: Recommendation,
    generated_at: datetime | None = None,
    *,
    prior_sensitivity: PriorSensitivityResult | None = None,
    decision_robustness: DecisionRobustnessResult | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable analysis report with full provenance.

    Schema 2.0 keeps all 1.x top-level and nested keys, adds application version,
    Monte Carlo diagnostics, prior sensitivity scenarios, and decision robustness
    results, and adds model assumptions and change factors to the recommendation.
    """

    if prior_sensitivity is not None and not isinstance(
        prior_sensitivity, PriorSensitivityResult
    ):
        raise TypeError("prior_sensitivity must be a PriorSensitivityResult or None.")
    if decision_robustness is not None and not isinstance(
        decision_robustness, DecisionRobustnessResult
    ):
        raise TypeError(
            "decision_robustness must be a DecisionRobustnessResult or None."
        )

    inputs = analysis.inputs
    timestamp = _utc_timestamp(generated_at)

    return {
        "report_version": REPORT_VERSION,
        "application": {
            "name": APP_NAME,
            "description": APP_DESCRIPTION,
            "version": APP_VERSION,
        },
        "timestamp": timestamp,
        "inputs": {
            "variant_a": {
                "visitors": inputs.visitors_a,
                "conversions": inputs.conversions_a,
                "non_conversions": inputs.visitors_a - inputs.conversions_a,
            },
            "variant_b": {
                "visitors": inputs.visitors_b,
                "conversions": inputs.conversions_b,
                "non_conversions": inputs.visitors_b - inputs.conversions_b,
            },
            "prior": {
                "family": "Beta",
                "alpha": float(inputs.prior_alpha),
                "beta": float(inputs.prior_beta),
                "applied_to": ["A", "B"],
            },
            "decision": {
                "confidence_threshold": float(inputs.confidence_threshold),
                "practical_equivalence_threshold": float(inputs.rope_threshold),
                "practical_equivalence_threshold_percentage_points": float(
                    inputs.rope_threshold * 100.0
                ),
            },
            "simulation": {
                "monte_carlo_samples_per_variant": inputs.mc_samples,
                "random_seed": inputs.seed,
            },
        },
        "prior": {
            "distribution": "Beta",
            "alpha": float(inputs.prior_alpha),
            "beta": float(inputs.prior_beta),
            "applied_to": ["A", "B"],
        },
        "posteriors": {
            "A": _posterior_report(analysis, "A"),
            "B": _posterior_report(analysis, "B"),
        },
        "metrics": _metrics_report(analysis),
        "simulation": {
            "method": (
                "Independent Monte Carlo draws from each Beta posterior using "
                "numpy.random.Generator (PCG64) with SeedSequence(seed).spawn(2)."
            ),
            "monte_carlo_samples_per_variant": inputs.mc_samples,
            "total_posterior_samples": inputs.mc_samples * 2,
            "random_seed": inputs.seed,
            "credible_level": analysis.credible_level,
            "samples_are_paired_by_replicate": True,
            "monte_carlo_standard_error_method": (
                "Wald sqrt(p_hat * (1 - p_hat) / N) for probabilities; "
                "sample SD divided by sqrt(N) for expected regret and difference mean."
            ),
            "numerical_cross_check_method": NUMERICAL_INTEGRATION_METHOD,
        },
        "monte_carlo_diagnostics": _monte_carlo_diagnostics_report(analysis),
        "prior_sensitivity": (
            _prior_sensitivity_report(prior_sensitivity)
            if prior_sensitivity is not None
            else {
                "enabled": False,
                "note": "Prior sensitivity analysis was not run for this report.",
            }
        ),
        "decision_robustness": (
            _decision_robustness_report(decision_robustness)
            if decision_robustness is not None
            else {
                "enabled": False,
                "note": "Decision robustness analysis was not run for this report.",
            }
        ),
        "recommendation": _recommendation_report(analysis, recommendation),
    }


def export_report_json(report: Mapping[str, Any]) -> str:
    """Serialize a report to strict, human-readable JSON."""

    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def report_filename(
    generated_at: datetime | None = None,
    extension: str = "json",
) -> str:
    """Return a timestamped download filename for a JSON or Markdown report."""

    suffix = extension.lower().lstrip(".")
    if suffix not in {"json", "md"}:
        raise ValueError("extension must be 'json' or 'md'.")
    moment = generated_at or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    return f"bayesbench-report-{moment.strftime('%Y%m%d-%H%M%SZ')}.{suffix}"
