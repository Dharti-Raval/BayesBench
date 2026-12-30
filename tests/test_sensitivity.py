"""Tests for prior sensitivity analysis and its classification criteria."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from bayes_engine import run_analysis
from decision_engine import recommend
from sensitivity import (
    SENSITIVITY_LABELS,
    analyze_prior_sensitivity,
    build_prior_specs,
    classify_sensitivity,
    prior_display_name,
)
from utils import EXAMPLE_INPUTS, validate_inputs


def make_inputs(**overrides: object):
    raw = copy.deepcopy(EXAMPLE_INPUTS)
    raw.update(overrides)
    return validate_inputs(raw)


def test_default_prior_sensitivity_has_four_scenarios_and_robust_conclusion() -> None:
    inputs = make_inputs()
    result = analyze_prior_sensitivity(inputs)

    assert len(result.scenarios) == 4
    assert [scenario.spec.key for scenario in result.scenarios] == [
        "uniform",
        "jeffreys",
        "weakly_informative",
        "user",
    ]
    assert result.scenarios[-1].spec.is_user_prior
    assert result.main_action == "choose_b"
    assert result.classification == "robust"
    assert result.classification_label == SENSITIVITY_LABELS["robust"]
    assert result.unique_prior_count == 3
    assert result.agreement_count == 3
    assert result.direction_stable
    assert result.duplicate_priors_present
    assert "does not establish universal prior robustness" in result.explanation
    assert result.probability_b_better_min <= result.probability_b_better_max

    uniform = result.scenarios[0]
    assert uniform.analysis.variant_a.posterior_alpha == pytest.approx(141.0)
    assert uniform.analysis.variant_a.posterior_beta == pytest.approx(1111.0)
    assert uniform.analysis.variant_b.posterior_alpha == pytest.approx(186.0)
    assert uniform.analysis.variant_b.posterior_beta == pytest.approx(1046.0)

    jeffreys = result.scenarios[1]
    assert jeffreys.analysis.variant_a.posterior_alpha == pytest.approx(140.5)
    assert jeffreys.analysis.variant_a.posterior_beta == pytest.approx(1110.5)

    weakly_informative = result.scenarios[2]
    assert weakly_informative.analysis.variant_a.posterior_alpha == pytest.approx(142.0)
    assert weakly_informative.analysis.variant_a.posterior_beta == pytest.approx(1112.0)

    user = result.user_scenario
    assert user.spec.alpha == pytest.approx(inputs.prior_alpha)
    assert user.spec.beta == pytest.approx(inputs.prior_beta)
    assert user.recommendation.action == recommend(run_analysis(inputs)).action


def test_prior_sensitivity_is_reproducible_and_does_not_change_main_analysis() -> None:
    inputs = make_inputs(mc_samples=100_000, seed=123)
    before = run_analysis(inputs)
    first = analyze_prior_sensitivity(inputs)
    second = analyze_prior_sensitivity(inputs)
    after = run_analysis(inputs)

    assert before.inputs.prior_alpha == after.inputs.prior_alpha == 1.0
    assert before.inputs.prior_beta == after.inputs.prior_beta == 1.0
    assert before.probability_b_better == after.probability_b_better
    assert first.classification == second.classification
    assert first.explanation == second.explanation
    for left, right in zip(first.scenarios, second.scenarios):
        assert left.recommendation.action == right.recommendation.action
        assert left.analysis.probability_b_better == right.analysis.probability_b_better
        np.testing.assert_array_equal(
            left.analysis.difference_samples,
            right.analysis.difference_samples,
        )


def test_classification_helper_distinguishes_all_three_categories() -> None:
    robust = classify_sensitivity(
        "choose_b",
        ["choose_b", "choose_b"],
        [0.90, 0.80],
    )
    assert robust[0] == "robust"
    assert robust[1] == SENSITIVITY_LABELS["robust"]
    assert robust[3] is True

    somewhat = classify_sensitivity(
        "collect_more_data",
        ["choose_a", "collect_more_data"],
        [0.10, 0.20],
    )
    assert somewhat[0] == "somewhat_sensitive"
    assert somewhat[3] is True
    assert "Variant A leads under every tested prior" in somewhat[2]
    assert "recommended action still changes" in somewhat[2]

    highly = classify_sensitivity(
        "collect_more_data",
        ["choose_a", "choose_b"],
        [0.10, 0.90],
    )
    assert highly[0] == "highly_sensitive"
    assert highly[3] is False
    assert "falls on both sides of 50%" in highly[2]

    tie = classify_sensitivity(
        "collect_more_data",
        ["collect_more_data", "choose_a"],
        [0.50, 0.60],
    )
    assert tie[0] == "highly_sensitive"
    assert tie[3] is False


def test_classification_helper_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        classify_sensitivity("choose_b", ["choose_b"], [])
    with pytest.raises(ValueError):
        classify_sensitivity("choose_b", ["not_an_action"], [0.5])
    with pytest.raises(ValueError):
        classify_sensitivity("choose_b", ["choose_b"], [1.1])


def test_real_highly_sensitive_case_flips_the_leading_variant() -> None:
    inputs = make_inputs(
        visitors_a=10,
        conversions_a=10,
        visitors_b=100,
        conversions_b=70,
        prior_alpha=20.0,
        prior_beta=20.0,
        mc_samples=100_000,
    )
    result = analyze_prior_sensitivity(inputs)

    assert result.classification == "highly_sensitive"
    assert result.direction_stable is False
    actions = {scenario.recommendation.action for scenario in result.scenarios}
    assert "choose_a" in actions
    assert "collect_more_data" in actions
    assert result.probability_b_better_min < 0.5 < result.probability_b_better_max
    assert "sensitive to the prior assumption" in result.explanation


def test_real_somewhat_sensitive_case_keeps_direction_but_changes_action() -> None:
    inputs = make_inputs(
        visitors_a=20,
        conversions_a=20,
        visitors_b=100,
        conversions_b=70,
        prior_alpha=20.0,
        prior_beta=20.0,
        mc_samples=100_000,
    )
    result = analyze_prior_sensitivity(inputs)

    assert result.classification == "somewhat_sensitive"
    assert result.direction_stable is True
    assert all(
        scenario.analysis.probability_b_better < 0.5
        for scenario in result.scenarios
    )
    actions = {scenario.recommendation.action for scenario in result.scenarios}
    assert "choose_a" in actions
    assert "collect_more_data" in actions
    assert "Variant A leads under every tested prior" in result.explanation


def test_prior_specs_and_display_names() -> None:
    specs = build_prior_specs(3.5, 4.5)
    assert [(spec.alpha, spec.beta) for spec in specs] == [
        (1.0, 1.0),
        (0.5, 0.5),
        (2.0, 2.0),
        (3.5, 4.5),
    ]
    assert specs[-1].is_user_prior
    assert prior_display_name(specs[-1]) == "Your selected prior · Beta(3.5, 4.5)"
    assert prior_display_name(specs[0]) == "Uniform prior · Beta(1, 1)"
