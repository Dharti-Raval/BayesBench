"""Tests for decision rules, explanations, and all four recommendation actions."""

from __future__ import annotations

import numpy as np
import pytest

from bayes_engine import (
    AnalysisInputs,
    BayesianAnalysis,
    DifferenceSummary,
    VariantResult,
    run_analysis,
)
from decision_engine import ACTION_TITLES, Recommendation, decide_action, recommend
from utils import EXAMPLE_INPUTS, validate_inputs


def make_analysis(
    *,
    p_b: float,
    p_a: float,
    p_rope: float,
    regret_a: float,
    regret_b: float,
    confidence: float = 0.95,
    rope: float = 0.01,
    diff_lower: float = 0.012,
    diff_upper: float = 0.065,
    p_equal: float | None = None,
) -> BayesianAnalysis:
    """Build a controlled analysis object for testing the decision rule."""

    if p_equal is None:
        p_equal = max(0.0, 1.0 - p_a - p_b)
    mean_difference = regret_a - regret_b

    variant_a = VariantResult(
        name="A",
        visitors=1_000,
        conversions=100,
        failures=900,
        observed_rate=0.10,
        posterior_alpha=101.0,
        posterior_beta=901.0,
        posterior_mean=0.10,
        posterior_median=0.10,
        posterior_sd=0.01,
        credible_lower=0.082,
        credible_upper=0.120,
    )
    variant_b = VariantResult(
        name="B",
        visitors=1_000,
        conversions=100,
        failures=900,
        observed_rate=0.10,
        posterior_alpha=101.0,
        posterior_beta=901.0,
        posterior_mean=0.10,
        posterior_median=0.10,
        posterior_sd=0.01,
        credible_lower=0.082,
        credible_upper=0.120,
    )
    inputs = AnalysisInputs(
        visitors_a=1_000,
        conversions_a=100,
        visitors_b=1_000,
        conversions_b=100,
        mc_samples=100_000,
        confidence_threshold=confidence,
        rope_threshold=rope,
        seed=42,
    )
    return BayesianAnalysis(
        inputs=inputs,
        variant_a=variant_a,
        variant_b=variant_b,
        probability_b_better=p_b,
        probability_a_better=p_a,
        probability_equal=p_equal,
        probability_practical_equivalence=p_rope,
        expected_regret_a=regret_a,
        expected_regret_b=regret_b,
        difference=DifferenceSummary(
            mean=mean_difference,
            median=mean_difference,
            sd=0.01,
            credible_lower=diff_lower,
            credible_upper=diff_upper,
        ),
        credible_level=0.95,
        difference_samples=np.array([mean_difference]),
    )


def assert_no_overclaiming(recommendation: Recommendation) -> None:
    combined = " ".join(
        [
            recommendation.summary,
            *recommendation.justification,
            *recommendation.uncertainty_notes,
            *recommendation.model_assumptions,
            *recommendation.what_could_change,
        ]
    ).lower()
    for forbidden in ("guarantee", "guaranteed", "certainly", "proven", "definitely"):
        assert forbidden not in combined
    assert "not proof" in combined
    assert recommendation.model_assumptions
    assert recommendation.what_could_change
    assert "decision heuristic" in combined
    assert "not from an objective truth" in combined
    assert "more data" in combined
    assert "different prior" in combined
    assert "different decision settings" in combined


# --- Rule behavior -------------------------------------------------------------


def test_choose_b_when_confidence_rope_and_regret_all_agree() -> None:
    analysis = make_analysis(
        p_b=0.997,
        p_a=0.003,
        p_rope=0.02,
        regret_a=0.0384,
        regret_b=0.00001,
    )
    rec = recommend(analysis)

    assert rec.action == "choose_b"
    assert rec.title == "Choose B"
    assert rec.title == ACTION_TITLES["choose_b"]
    assert "99.70%" in rec.summary
    assert "95.00%" in rec.summary
    combined = " ".join(rec.justification)
    assert "probability of superiority" in combined.lower()
    assert "lower expected loss" in combined
    assert "practical equivalence is not established" in combined
    assert "3.84 pp" in combined
    assert_no_overclaiming(rec)


def test_choose_a_is_symmetric() -> None:
    analysis = make_analysis(
        p_a=0.991,
        p_b=0.009,
        p_rope=0.03,
        regret_a=0.0002,
        regret_b=0.025,
        diff_lower=-0.055,
        diff_upper=-0.005,
    )
    rec = recommend(analysis)

    assert rec.action == "choose_a"
    assert rec.title == "Choose A"
    assert "99.10%" in rec.summary
    assert "Variant A" in rec.summary
    assert "0.02 pp" in rec.summary
    combined = " ".join(rec.justification)
    assert "pA − pB" in combined
    assert_no_overclaiming(rec)


def test_exact_threshold_qualifies_but_just_below_does_not() -> None:
    at_threshold = make_analysis(
        p_b=0.95,
        p_a=0.05,
        p_rope=0.01,
        regret_a=0.02,
        regret_b=0.001,
        diff_lower=0.002,
        diff_upper=0.05,
    )
    assert recommend(at_threshold).action == "choose_b"

    below_threshold = make_analysis(
        p_b=0.9499,
        p_a=0.0501,
        p_rope=0.01,
        regret_a=0.02,
        regret_b=0.001,
        diff_lower=0.002,
        diff_upper=0.05,
    )
    rec = recommend(below_threshold)
    assert rec.action == "collect_more_data"
    assert "Neither superiority probability reaches" in " ".join(rec.justification)


def test_probability_above_fifty_percent_alone_does_not_select_a_variant() -> None:
    analysis = make_analysis(
        p_b=0.78,
        p_a=0.22,
        p_rope=0.30,
        regret_a=0.012,
        regret_b=0.004,
        diff_lower=-0.01,
        diff_upper=0.03,
    )
    rec = recommend(analysis)

    assert rec.action == "collect_more_data"
    assert rec.title == "Collect more data"
    assert "95.00%" in " ".join(rec.justification)
    assert "78.00%" in " ".join(rec.justification)


def test_practical_equivalence_takes_precedence() -> None:
    analysis = make_analysis(
        p_b=0.52,
        p_a=0.48,
        p_rope=0.95,
        regret_a=0.00045,
        regret_b=0.00040,
        diff_lower=-0.004,
        diff_upper=0.005,
    )
    rec = recommend(analysis)

    assert rec.action == "no_meaningful_difference"
    assert rec.title == "No meaningful difference established"
    assert "practically equivalent" in rec.summary.lower()
    justification = " ".join(rec.justification)
    assert "95.00%" in justification
    assert "Neither superiority probability reaches" in justification
    assert_no_overclaiming(rec)
    assert "does not mean the variants are identical" in " ".join(rec.uncertainty_notes).lower()


def test_practical_equivalence_precedence_when_superiority_also_clears_threshold() -> None:
    analysis = make_analysis(
        p_a=0.99,
        p_b=0.01,
        p_rope=0.96,
        regret_a=0.0002,
        regret_b=0.0003,
        diff_lower=-0.012,
        diff_upper=0.002,
    )
    rec = recommend(analysis)

    assert rec.action == "no_meaningful_difference"
    justification = " ".join(rec.justification)
    assert "clears the 95.00% superiority threshold" in justification
    assert "practical-equivalence result takes precedence" in justification
    assert "Neither superiority probability reaches" not in justification
    assert_no_overclaiming(rec)


def test_expected_regret_guard_prevents_selecting_the_probability_leader() -> None:
    # Probability favors B, but choosing B would have higher expected regret.
    analysis = make_analysis(
        p_b=0.99,
        p_a=0.01,
        p_rope=0.02,
        regret_a=0.010,
        regret_b=0.020,
        diff_lower=-0.03,
        diff_upper=0.005,
    )
    rec = recommend(analysis)

    assert rec.action == "collect_more_data"
    justification = " ".join(rec.justification)
    assert "would not have lower expected regret" in justification
    assert "does not select B" in justification
    assert "below your 95.00% confidence threshold" in justification


def test_collect_more_data_explanation_covers_all_metrics() -> None:
    analysis = make_analysis(
        p_b=0.72,
        p_a=0.28,
        p_rope=0.20,
        regret_a=0.011,
        regret_b=0.004,
        diff_lower=-0.005,
        diff_upper=0.028,
    )
    rec = recommend(analysis)

    assert rec.action == "collect_more_data"
    assert rec.title == "Collect more data"
    assert "More data" in rec.summary
    justification = " ".join(rec.justification)
    assert "72.00%" in justification
    assert "28.00%" in justification
    assert "20.00%" in justification
    assert "0.40 pp" in justification
    assert "lower expected loss" in justification
    assert_no_overclaiming(rec)
    uncertainty = " ".join(rec.uncertainty_notes)
    assert "not evidence that A and B are equal" in uncertainty
    assert "practical-equivalence band" in uncertainty


def test_thresholds_are_configurable() -> None:
    analysis = make_analysis(
        p_b=0.90,
        p_a=0.10,
        p_rope=0.05,
        regret_a=0.02,
        regret_b=0.003,
        confidence=0.90,
        rope=0.02,
        diff_lower=0.01,
        diff_upper=0.04,
    )
    rec = recommend(analysis)
    assert rec.action == "choose_b"
    assert "90.00%" in rec.summary
    assert "±2.00 pp" in " ".join(rec.uncertainty_notes)

    stricter = make_analysis(
        p_b=0.90,
        p_a=0.10,
        p_rope=0.05,
        regret_a=0.02,
        regret_b=0.003,
        confidence=0.95,
        rope=0.02,
        diff_lower=0.01,
        diff_upper=0.04,
    )
    assert recommend(stricter).action == "collect_more_data"


def test_zero_rope_is_described_as_zero_margin() -> None:
    analysis = make_analysis(
        p_b=0.60,
        p_a=0.40,
        p_rope=0.0,
        regret_a=0.002,
        regret_b=0.001,
        confidence=0.95,
        rope=0.0,
        diff_lower=-0.002,
        diff_upper=0.006,
    )
    rec = recommend(analysis)
    assert rec.action == "collect_more_data"
    combined = " ".join(rec.justification + rec.uncertainty_notes)
    assert "0.00 pp" in combined


# --- Integration with the real engine -----------------------------------------


def _recommend_from_raw(raw: dict[str, object]) -> Recommendation:
    analysis = run_analysis(validate_inputs(raw))
    return recommend(analysis)


def test_example_data_recommends_variant_b() -> None:
    rec = _recommend_from_raw(dict(EXAMPLE_INPUTS))
    assert rec.action == "choose_b"
    assert rec.title == "Choose B"
    assert "not proof" in " ".join(rec.uncertainty_notes).lower()
    assert "99." in rec.summary  # probability of superiority is shown with its number
    assert_no_overclaiming(rec)


def test_swapped_example_data_recommends_variant_a() -> None:
    raw = dict(EXAMPLE_INPUTS)
    raw["visitors_a"], raw["visitors_b"] = raw["visitors_b"], raw["visitors_a"]
    raw["conversions_a"], raw["conversions_b"] = raw["conversions_b"], raw["conversions_a"]
    rec = _recommend_from_raw(raw)
    assert rec.action == "choose_a"
    assert rec.title == "Choose A"


def test_small_experiment_requests_more_data() -> None:
    raw = dict(EXAMPLE_INPUTS)
    raw.update(
        visitors_a=200,
        conversions_a=20,
        visitors_b=200,
        conversions_b=24,
        mc_samples=100_000,
    )
    analysis = run_analysis(validate_inputs(raw))
    assert 0.5 < analysis.probability_b_better < 0.95
    assert analysis.probability_practical_equivalence < 0.95
    rec = recommend(analysis)
    assert rec.action == "collect_more_data"
    assert rec.title == "Collect more data"


def test_large_experiment_with_tiny_difference_establishes_practical_equivalence() -> None:
    raw = dict(EXAMPLE_INPUTS)
    raw.update(
        visitors_a=100_000,
        conversions_a=10_000,
        visitors_b=100_000,
        conversions_b=10_050,
        mc_samples=100_000,
        seed=11,
    )
    analysis = run_analysis(validate_inputs(raw))
    assert analysis.probability_practical_equivalence >= 0.95
    rec = recommend(analysis)
    assert rec.action == "no_meaningful_difference"
    assert rec.title == "No meaningful difference established"


def test_decide_action_is_the_shared_rule_for_all_four_outcomes() -> None:
    cases = (
        ({"probability_b_better": 0.99, "probability_a_better": 0.01, "probability_practical_equivalence": 0.02, "expected_regret_a": 0.03, "expected_regret_b": 0.001}, "choose_b"),
        ({"probability_b_better": 0.01, "probability_a_better": 0.99, "probability_practical_equivalence": 0.02, "expected_regret_a": 0.001, "expected_regret_b": 0.03}, "choose_a"),
        ({"probability_b_better": 0.70, "probability_a_better": 0.30, "probability_practical_equivalence": 0.20, "expected_regret_a": 0.01, "expected_regret_b": 0.004}, "collect_more_data"),
        ({"probability_b_better": 0.52, "probability_a_better": 0.48, "probability_practical_equivalence": 0.96, "expected_regret_a": 0.0004, "expected_regret_b": 0.0003}, "no_meaningful_difference"),
    )
    for values, expected in cases:
        assert decide_action(**values, confidence_threshold=0.95) == expected


def test_decide_action_boundaries_and_invalid_values() -> None:
    base = dict(
        probability_b_better=0.95,
        probability_a_better=0.05,
        probability_practical_equivalence=0.01,
        expected_regret_a=0.02,
        expected_regret_b=0.001,
    )
    assert decide_action(**base, confidence_threshold=0.95) == "choose_b"
    assert decide_action(**base, confidence_threshold=0.9501) == "collect_more_data"

    rope_boundary = dict(base, probability_practical_equivalence=0.95)
    assert decide_action(**rope_boundary, confidence_threshold=0.95) == "no_meaningful_difference"

    regret_tie = dict(base, expected_regret_a=0.001, expected_regret_b=0.001)
    assert decide_action(**regret_tie, confidence_threshold=0.95) == "collect_more_data"

    with pytest.raises(ValueError):
        decide_action(**dict(base, probability_b_better=1.1), confidence_threshold=0.95)
    with pytest.raises(ValueError):
        decide_action(**base, confidence_threshold=1.0)
    with pytest.raises(ValueError):
        decide_action(**dict(base, expected_regret_a=-0.1), confidence_threshold=0.95)


def test_all_four_recommendation_actions_are_reachable() -> None:
    default = _recommend_from_raw(dict(EXAMPLE_INPUTS))
    swapped_raw = dict(EXAMPLE_INPUTS)
    swapped_raw["conversions_a"], swapped_raw["conversions_b"] = 185, 140
    swapped = _recommend_from_raw(swapped_raw)
    small = dict(EXAMPLE_INPUTS, visitors_a=200, conversions_a=20, visitors_b=200, conversions_b=24)
    more_data = _recommend_from_raw(small)
    equivalent = dict(
        EXAMPLE_INPUTS,
        visitors_a=100_000,
        conversions_a=10_000,
        visitors_b=100_000,
        conversions_b=10_050,
        seed=11,
    )
    no_difference = _recommend_from_raw(equivalent)

    assert [default.action, swapped.action, more_data.action, no_difference.action] == [
        "choose_b",
        "choose_a",
        "collect_more_data",
        "no_meaningful_difference",
    ]
