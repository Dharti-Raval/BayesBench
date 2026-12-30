"""Tests for decision robustness across confidence thresholds and margins."""

from __future__ import annotations

import copy

import pytest

from bayes_engine import run_analysis
from decision_engine import ACTION_TITLES, decide_action, recommend
from robustness import (
    DEFAULT_CONFIDENCE_THRESHOLDS,
    ROBUSTNESS_NOTE,
    evaluate_decision_robustness,
)
from utils import EXAMPLE_INPUTS, validate_inputs


def make_inputs(**overrides: object):
    raw = copy.deepcopy(EXAMPLE_INPUTS)
    raw.update(overrides)
    return validate_inputs(raw)


def test_default_robustness_grid_includes_current_settings_and_matches_recommendation() -> None:
    inputs = make_inputs(mc_samples=100_000)
    analysis = run_analysis(inputs)
    result = evaluate_decision_robustness(analysis)

    assert result.current_confidence_threshold == pytest.approx(0.95)
    assert result.current_margin == pytest.approx(0.01)
    assert 0.95 in result.thresholds
    assert 0.01 in result.margins
    assert result.tested_settings == len(result.thresholds) * len(result.margins)
    assert result.current_action == recommend(analysis).action
    assert result.current_title == ACTION_TITLES[result.current_action]
    assert result.agreement_count <= result.tested_settings
    assert 0.0 <= result.agreement_share <= 1.0
    assert result.is_stable == (result.agreement_count == result.tested_settings)
    assert "statistical evidence" in result.explanation.lower()
    assert "fixed" in ROBUSTNESS_NOTE
    assert "not cover every possible choice" in ROBUSTNESS_NOTE

    current_cell = result.cell_for(0.95, 0.01)
    assert current_cell.is_current
    assert current_cell.action == result.current_action
    assert current_cell.probability_practical_equivalence == pytest.approx(
        analysis.probability_practical_equivalence
    )


def test_every_cell_uses_the_shared_decision_rule() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000))
    result = evaluate_decision_robustness(analysis)

    for row in result.rows:
        for cell in row.cells:
            expected = decide_action(
                probability_b_better=analysis.probability_b_better,
                probability_a_better=analysis.probability_a_better,
                probability_practical_equivalence=cell.probability_practical_equivalence,
                expected_regret_a=analysis.expected_regret_a,
                expected_regret_b=analysis.expected_regret_b,
                confidence_threshold=cell.confidence_threshold,
            )
            assert cell.action == expected
            assert cell.title == ACTION_TITLES[expected]


def test_rope_probability_is_monotone_in_the_margin() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000))
    result = evaluate_decision_robustness(analysis)

    for row in result.rows:
        probabilities = [
            cell.probability_practical_equivalence for cell in row.cells
        ]
        assert probabilities == sorted(probabilities)


def test_custom_grids_are_merged_with_current_settings() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000))
    result = evaluate_decision_robustness(
        analysis,
        confidence_thresholds=(0.90, 0.95),
        margin_thresholds_pp=(0.0, 1.0, 2.0),
    )

    assert result.thresholds == (0.90, 0.95)
    assert result.margins == (0.0, 0.01, 0.02)
    assert result.tested_settings == 6
    assert result.cell_for(0.95, 0.01).is_current


def test_robustness_is_reproducible() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000))
    first = evaluate_decision_robustness(analysis)
    second = evaluate_decision_robustness(analysis)

    assert first == second
    assert first.explanation == second.explanation


def test_robustness_rejects_invalid_grids() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000))
    with pytest.raises(ValueError):
        evaluate_decision_robustness(analysis, confidence_thresholds=(0.0, 0.95))
    with pytest.raises(ValueError):
        evaluate_decision_robustness(analysis, confidence_thresholds=(0.95, 1.0))
    with pytest.raises(ValueError):
        evaluate_decision_robustness(analysis, margin_thresholds_pp=(-1.0, 1.0))
    with pytest.raises(ValueError):
        evaluate_decision_robustness(analysis, margin_thresholds_pp=(100.0,))
    with pytest.raises(ValueError):
        evaluate_decision_robustness(
            analysis,
            margin_thresholds=(0.01,),
            margin_thresholds_pp=(1.0,),
        )


def test_default_grid_contains_more_than_one_action_for_the_example() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000))
    result = evaluate_decision_robustness(analysis)
    actions = {
        cell.action for row in result.rows for cell in row.cells
    }
    assert "choose_b" in actions
    assert len(actions) >= 2
    assert DEFAULT_CONFIDENCE_THRESHOLDS[0] == 0.80


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("very_small_sample", dict(visitors_a=5, conversions_a=1, visitors_b=5, conversions_b=2)),
        ("zero_conversions", dict(visitors_a=100, conversions_a=0, visitors_b=100, conversions_b=0)),
        ("all_conversions", dict(visitors_a=100, conversions_a=100, visitors_b=100, conversions_b=100)),
        (
            "highly_asymmetric_prior",
            dict(
                visitors_a=50,
                conversions_a=20,
                visitors_b=50,
                conversions_b=25,
                prior_alpha=0.05,
                prior_beta=50.0,
            ),
        ),
        (
            "strong_prior",
            dict(
                visitors_a=50,
                conversions_a=20,
                visitors_b=50,
                conversions_b=25,
                prior_alpha=10_000.0,
                prior_beta=10_000.0,
            ),
        ),
        (
            "nearly_identical_variants",
            dict(visitors_a=10_000, conversions_a=1_000, visitors_b=10_000, conversions_b=1_001),
        ),
        (
            "large_documented_limit",
            dict(
                visitors_a=1_000_000_000,
                conversions_a=100_000_000,
                visitors_b=1_000_000_000,
                conversions_b=100_000_500,
            ),
        ),
    ],
)
def test_robustness_handles_edge_experiments_and_priors(
    label: str, overrides: dict[str, object]
) -> None:
    """Grid analysis stays valid for small, boundary, asymmetric, strong-prior, and huge-count cases."""

    inputs = make_inputs(mc_samples=100_000, **overrides)
    analysis = run_analysis(inputs, include_numerical_check=False)
    result = evaluate_decision_robustness(analysis)

    assert label
    assert result.tested_settings == len(result.thresholds) * len(result.margins)
    assert result.current_action == recommend(analysis).action
    assert 0 <= result.agreement_count <= result.tested_settings
    assert result.is_stable == (result.agreement_count == result.tested_settings)
    for row in result.rows:
        for cell in row.cells:
            assert cell.action in ACTION_TITLES
            assert 0.0 <= cell.probability_practical_equivalence <= 1.0
            assert cell.title == ACTION_TITLES[cell.action]
