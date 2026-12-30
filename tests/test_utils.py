"""Tests for input validation, JSON report export, and shared utilities."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from bayes_engine import run_analysis
from decision_engine import recommend
from reporting import build_markdown_report, export_report_markdown
from robustness import evaluate_decision_robustness
from sensitivity import analyze_prior_sensitivity
from utils import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MC_SAMPLES,
    DEFAULT_PRIOR_ALPHA,
    DEFAULT_PRIOR_BETA,
    DEFAULT_ROPE,
    DEFAULT_SEED,
    EXAMPLE_INPUTS,
    MAX_MC_SAMPLES,
    MAX_PRIOR_PARAMETER,
    MAX_SEED,
    MAX_VISITORS,
    MIN_MC_SAMPLES,
    MIN_PRIOR_PARAMETER,
    ValidationError,
    build_report,
    export_report_json,
    report_filename,
    validate_inputs,
)


def raw(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = copy.deepcopy(EXAMPLE_INPUTS)
    data.update(overrides)
    return data


def error_text(exc_info: pytest.ExceptionInfo[ValidationError]) -> str:
    return str(exc_info.value)


# --- Validation: invalid inputs ------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"visitors_a": 0}, "Variant A visitors must be between 1 and 1,000,000,000"),
        ({"visitors_a": -25}, "Variant A visitors must be between 1 and 1,000,000,000"),
        ({"visitors_b": 0}, "Variant B visitors must be between 1 and 1,000,000,000"),
        ({"visitors_b": -1}, "Variant B visitors must be between 1 and 1,000,000,000"),
        ({"visitors_a": 10.5}, "Variant A visitors must be a whole number"),
        ({"visitors_b": "1000"}, "Variant B visitors must be a whole number"),
        ({"visitors_a": True}, "Variant A visitors must be a whole number"),
        ({"visitors_a": MAX_VISITORS + 1}, "Variant A visitors must be between 1 and 1,000,000,000"),
        ({"conversions_a": -1}, "Variant A conversions cannot be negative"),
        ({"conversions_b": 1231}, "Variant B conversions (1,231) cannot be greater than visitors (1,230)"),
        ({"visitors_a": 100, "conversions_a": 101}, "Variant A conversions (101) cannot be greater than visitors (100)"),
        ({"conversions_a": 1.5}, "Variant A conversions must be a whole number"),
        ({"conversions_a": None}, "Enter a value for Variant A conversions"),
        ({"conversions_b": None}, "Enter a value for Variant B conversions"),
        ({"visitors_a": None}, "Enter a value for Variant A visitors"),
    ],
)
def test_variant_data_validation(overrides: dict[str, object], expected: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs(raw(**overrides))
    assert expected in error_text(exc_info)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"prior_alpha": 0.0}, "Prior alpha must be between 0.05 and 1,000,000"),
        ({"prior_alpha": -2.0}, "Prior alpha must be between 0.05 and 1,000,000"),
        ({"prior_alpha": 0.049}, "Prior alpha must be between 0.05 and 1,000,000"),
        ({"prior_alpha": MAX_PRIOR_PARAMETER + 1}, "Prior alpha must be between 0.05 and 1,000,000"),
        ({"prior_alpha": "1.0"}, "Prior alpha must be a number"),
        ({"prior_alpha": float("nan")}, "Prior alpha must be a finite number"),
        ({"prior_beta": 0.0}, "Prior beta must be between 0.05 and 1,000,000"),
        ({"prior_beta": -1.0}, "Prior beta must be between 0.05 and 1,000,000"),
        ({"prior_beta": 0.001}, "Prior beta must be between 0.05 and 1,000,000"),
        ({"prior_beta": float("inf")}, "Prior beta must be a finite number"),
        ({"prior_beta": None}, "Enter a value for Prior beta"),
        ({"prior_alpha": True}, "Prior alpha must be a number"),
    ],
)
def test_prior_validation(overrides: dict[str, object], expected: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs(raw(**overrides))
    assert expected in error_text(exc_info)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"confidence_threshold": 0.5}, "greater than 0.50 and less than 1.00"),
        ({"confidence_threshold": 0.49}, "greater than 0.50 and less than 1.00"),
        ({"confidence_threshold": 1.0}, "greater than 0.50 and less than 1.00"),
        ({"confidence_threshold": 1.2}, "greater than 0.50 and less than 1.00"),
        ({"confidence_threshold": float("nan")}, "must be a finite number"),
        ({"confidence_threshold": None}, "Enter a value for Decision confidence threshold"),
        ({"rope_threshold": -0.0001}, "at least 0 and less than 1.00"),
        ({"rope_threshold": 1.0}, "at least 0 and less than 1.00"),
        ({"rope_threshold": float("nan")}, "must be a finite number"),
        ({"rope_threshold": "0.01"}, "must be a number"),
        ({"rope_threshold": None}, "Enter a value for Practical-equivalence threshold"),
    ],
)
def test_decision_setting_validation(overrides: dict[str, object], expected: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs(raw(**overrides))
    assert expected in error_text(exc_info)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"mc_samples": MIN_MC_SAMPLES - 1}, "Monte Carlo sample count must be a whole number between 100,000 and 2,000,000"),
        ({"mc_samples": 1_000}, "Monte Carlo sample count must be a whole number between 100,000 and 2,000,000"),
        ({"mc_samples": MAX_MC_SAMPLES + 1}, "Monte Carlo sample count must be a whole number between 100,000 and 2,000,000"),
        ({"mc_samples": 250_000.5}, "Monte Carlo sample count must be a whole number"),
        ({"mc_samples": None}, "Enter a value for Monte Carlo sample count"),
        ({"mc_samples": "200000"}, "Monte Carlo sample count must be a whole number"),
        ({"seed": -1}, "Random seed must be a whole number between 0 and 4,294,967,295"),
        ({"seed": MAX_SEED + 1}, "Random seed must be a whole number between 0 and 4,294,967,295"),
        ({"seed": 1.5}, "Random seed must be a whole number"),
        ({"seed": None}, "Enter a value for Random seed"),
    ],
)
def test_simulation_setting_validation(overrides: dict[str, object], expected: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs(raw(**overrides))
    assert expected in error_text(exc_info)


def test_missing_required_fields_are_rejected() -> None:
    data = raw()
    del data["visitors_a"]
    del data["conversions_b"]
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs(data)
    message = error_text(exc_info)
    assert "Enter a value for Variant A visitors." in message
    assert "Enter a value for Variant B conversions." in message
    assert len(exc_info.value.errors) == 2


def test_empty_input_mapping_lists_every_missing_required_field() -> None:
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs({})
    message = error_text(exc_info)
    for field in (
        "Variant A visitors",
        "Variant A conversions",
        "Variant B visitors",
        "Variant B conversions",
    ):
        assert f"Enter a value for {field}." in message
    assert len(exc_info.value.errors) == 4


def test_non_mapping_inputs_are_rejected() -> None:
    for invalid in (None, [], ["a"], "inputs", 123):
        with pytest.raises(ValidationError, match="mapping"):
            validate_inputs(invalid)  # type: ignore[arg-type]


def test_multiple_errors_are_collected_together() -> None:
    data = raw(
        visitors_a=0,
        conversions_b=-5,
        prior_alpha=0.0,
        mc_samples=10,
        confidence_threshold=1.0,
        rope_threshold=2.0,
        seed=-3,
    )
    with pytest.raises(ValidationError) as exc_info:
        validate_inputs(data)
    errors = exc_info.value.errors
    assert len(errors) == 7
    message = error_text(exc_info)
    for fragment in (
        "Variant A visitors",
        "Variant B conversions cannot be negative",
        "Prior alpha",
        "Monte Carlo sample count",
        "Decision confidence threshold",
        "Practical-equivalence threshold",
        "Random seed",
    ):
        assert fragment in message


# --- Validation: valid boundaries and defaults ---------------------------------


def test_valid_boundary_inputs_are_accepted_and_normalized() -> None:
    data = raw(
        visitors_a=1,
        conversions_a=0,
        visitors_b=1,
        conversions_b=1,
        prior_alpha=MIN_PRIOR_PARAMETER,
        prior_beta=MAX_PRIOR_PARAMETER,
        mc_samples=MIN_MC_SAMPLES,
        confidence_threshold=0.5001,
        rope_threshold=0.0,
        seed=0,
    )
    inputs = validate_inputs(data)
    assert inputs.visitors_a == 1 and inputs.conversions_a == 0
    assert inputs.visitors_b == 1 and inputs.conversions_b == 1
    assert inputs.prior_alpha == MIN_PRIOR_PARAMETER
    assert inputs.prior_beta == MAX_PRIOR_PARAMETER
    assert inputs.mc_samples == MIN_MC_SAMPLES
    assert inputs.confidence_threshold == pytest.approx(0.5001)
    assert inputs.rope_threshold == 0.0
    assert inputs.seed == 0
    assert isinstance(inputs.visitors_a, int)
    assert isinstance(inputs.prior_alpha, float)


def test_upper_boundaries_are_accepted() -> None:
    data = raw(
        visitors_a=MAX_VISITORS,
        conversions_a=MAX_VISITORS,
        visitors_b=MAX_VISITORS,
        conversions_b=0,
        prior_alpha=MAX_PRIOR_PARAMETER,
        prior_beta=MAX_PRIOR_PARAMETER,
        mc_samples=MAX_MC_SAMPLES,
        confidence_threshold=0.9999,
        rope_threshold=0.999,
        seed=MAX_SEED,
    )
    inputs = validate_inputs(data)
    assert inputs.mc_samples == MAX_MC_SAMPLES
    assert inputs.seed == MAX_SEED
    assert inputs.rope_threshold == pytest.approx(0.999)
    assert inputs.visitors_a == MAX_VISITORS and inputs.conversions_b == 0


def test_optional_fields_use_documented_defaults_when_absent() -> None:
    inputs = validate_inputs(
        {"visitors_a": 100, "conversions_a": 10, "visitors_b": 100, "conversions_b": 12}
    )
    assert inputs.prior_alpha == DEFAULT_PRIOR_ALPHA == 1.0
    assert inputs.prior_beta == DEFAULT_PRIOR_BETA == 1.0
    assert inputs.mc_samples == DEFAULT_MC_SAMPLES == 200_000
    assert inputs.confidence_threshold == DEFAULT_CONFIDENCE == 0.95
    assert inputs.rope_threshold == DEFAULT_ROPE == 0.01
    assert inputs.seed == DEFAULT_SEED == 42


def test_numpy_integer_counts_are_accepted() -> None:
    inputs = validate_inputs(
        raw(
            visitors_a=np.int64(500),
            conversions_a=np.int64(50),
            visitors_b=np.int32(600),
            conversions_b=np.int32(70),
            seed=np.int64(7),
        )
    )
    assert inputs.visitors_a == 500 and isinstance(inputs.visitors_a, int)
    assert inputs.seed == 7 and isinstance(inputs.seed, int)


def test_validation_error_preserves_error_list() -> None:
    err = ValidationError(["first", "second"])
    assert err.errors == ("first", "second")
    assert str(err) == "first second"
    assert ValidationError("single").errors == ("single",)
    assert ValidationError([]).errors == ("Invalid input.",)


def test_existing_example_is_valid() -> None:
    inputs = validate_inputs(EXAMPLE_INPUTS)
    assert inputs.mc_samples >= MIN_MC_SAMPLES
    assert inputs.rope_threshold == pytest.approx(0.01)


# --- JSON report ----------------------------------------------------------------


def _example_analysis_and_recommendation():
    analysis = run_analysis(validate_inputs(dict(EXAMPLE_INPUTS)))
    recommendation = recommend(analysis)
    return analysis, recommendation


def test_report_contains_all_required_sections_and_values() -> None:
    analysis, recommendation = _example_analysis_and_recommendation()
    generated_at = datetime(2026, 12, 15, 12, 30, 45, tzinfo=timezone.utc)
    report = build_report(analysis, recommendation, generated_at=generated_at)

    assert set(report) >= {
        "timestamp",
        "inputs",
        "prior",
        "posteriors",
        "metrics",
        "simulation",
        "recommendation",
    }
    assert report["timestamp"] == "2026-12-15T12:30:45Z"

    assert report["inputs"]["variant_a"] == {
        "visitors": 1_250,
        "conversions": 140,
        "non_conversions": 1_110,
    }
    assert report["inputs"]["variant_b"] == {
        "visitors": 1_230,
        "conversions": 185,
        "non_conversions": 1_045,
    }
    assert report["inputs"]["prior"]["alpha"] == 1.0
    assert report["inputs"]["prior"]["beta"] == 1.0
    assert report["inputs"]["decision"]["confidence_threshold"] == 0.95
    assert report["inputs"]["decision"]["practical_equivalence_threshold"] == 0.01
    assert report["inputs"]["decision"]["practical_equivalence_threshold_percentage_points"] == 1.0
    assert report["inputs"]["simulation"]["monte_carlo_samples_per_variant"] == 200_000
    assert report["inputs"]["simulation"]["random_seed"] == 42

    assert report["prior"] == {
        "distribution": "Beta",
        "alpha": 1.0,
        "beta": 1.0,
        "applied_to": ["A", "B"],
    }

    posterior_a = report["posteriors"]["A"]
    posterior_b = report["posteriors"]["B"]
    assert posterior_a["distribution"] == "Beta"
    assert posterior_a["alpha"] == pytest.approx(analysis.variant_a.posterior_alpha)
    assert posterior_a["beta"] == pytest.approx(analysis.variant_a.posterior_beta)
    assert posterior_a["posterior_mean"] == pytest.approx(analysis.variant_a.posterior_mean, abs=1e-9)
    assert posterior_a["posterior_median"] == pytest.approx(analysis.variant_a.posterior_median, abs=1e-9)
    assert posterior_a["posterior_sd"] == pytest.approx(analysis.variant_a.posterior_sd, abs=1e-9)
    assert posterior_a["observed_conversion_rate"] == pytest.approx(140 / 1250)
    assert posterior_a["credible_interval"]["level"] == 0.95
    assert posterior_a["credible_interval"]["lower"] == pytest.approx(analysis.variant_a.credible_lower, abs=1e-9)
    assert posterior_a["credible_interval"]["upper"] == pytest.approx(analysis.variant_a.credible_upper, abs=1e-9)
    assert posterior_b["alpha"] == pytest.approx(analysis.variant_b.posterior_alpha)
    assert posterior_b["beta"] == pytest.approx(analysis.variant_b.posterior_beta)

    metrics = report["metrics"]
    assert metrics["probability_b_better_than_a"] == pytest.approx(analysis.probability_b_better, abs=1e-9)
    assert metrics["probability_a_better_than_b"] == pytest.approx(analysis.probability_a_better, abs=1e-9)
    assert metrics["probability_exact_tie"] == pytest.approx(analysis.probability_equal, abs=1e-9)
    assert metrics["probability_practical_equivalence"] == pytest.approx(
        analysis.probability_practical_equivalence, abs=1e-9
    )
    assert metrics["expected_regret_choose_a"] == pytest.approx(analysis.expected_regret_a, abs=1e-9)
    assert metrics["expected_regret_choose_b"] == pytest.approx(analysis.expected_regret_b, abs=1e-9)
    difference = metrics["difference_b_minus_a"]
    assert difference["mean"] == pytest.approx(analysis.difference.mean, abs=1e-9)
    assert difference["median"] == pytest.approx(analysis.difference.median, abs=1e-9)
    assert difference["sd"] == pytest.approx(analysis.difference.sd, abs=1e-9)
    assert difference["credible_interval"]["lower"] == pytest.approx(
        analysis.difference.credible_lower, abs=1e-9
    )
    assert difference["credible_interval"]["upper"] == pytest.approx(
        analysis.difference.credible_upper, abs=1e-9
    )

    simulation = report["simulation"]
    assert simulation["monte_carlo_samples_per_variant"] == 200_000
    assert simulation["total_posterior_samples"] == 400_000
    assert simulation["random_seed"] == 42
    assert simulation["credible_level"] == 0.95
    assert "SeedSequence" in simulation["method"]

    rec = report["recommendation"]
    assert rec["action"] == recommendation.action == "choose_b"
    assert rec["title"] == recommendation.title == "Choose B"
    assert rec["recommended_variant"] == "B"
    assert rec["leading_variant"] == "B"
    assert rec["summary"] == recommendation.summary
    assert rec["statistical_justification"] == list(recommendation.justification)
    assert rec["uncertainty_considerations"] == list(recommendation.uncertainty_notes)
    assert rec["probability_of_superiority"]["b_better_than_a"] == pytest.approx(
        analysis.probability_b_better, abs=1e-9
    )
    assert rec["expected_regret_if_choose_a"] == pytest.approx(analysis.expected_regret_a, abs=1e-9)
    assert rec["expected_regret_if_choose_b"] == pytest.approx(analysis.expected_regret_b, abs=1e-9)
    assert rec["expected_regret_if_recommended_action"] == pytest.approx(
        analysis.expected_regret_b, abs=1e-9
    )
    assert rec["decision_confidence_threshold"] == 0.95
    assert rec["practical_equivalence_threshold"] == 0.01


def test_report_json_round_trip_is_strict_and_serializable() -> None:
    analysis, recommendation = _example_analysis_and_recommendation()
    report = build_report(analysis, recommendation)
    text = export_report_json(report)
    assert text.endswith("\n")
    parsed = json.loads(text)
    assert parsed == report
    assert "NaN" not in text
    assert "Infinity" not in text
    assert isinstance(parsed["metrics"]["probability_b_better_than_a"], float)


def test_report_without_selected_variant_uses_null_regret() -> None:
    raw_data = raw(visitors_a=200, conversions_a=20, visitors_b=200, conversions_b=24)
    analysis = run_analysis(validate_inputs(raw_data))
    recommendation = recommend(analysis)
    assert recommendation.action == "collect_more_data"
    report = build_report(analysis, recommendation)
    rec = report["recommendation"]
    assert rec["recommended_variant"] is None
    assert rec["expected_regret_if_recommended_action"] is None
    assert rec["action"] == "collect_more_data"
    json.loads(export_report_json(report))


def test_report_timestamp_converts_to_utc_and_filename_is_timestamped() -> None:
    analysis, recommendation = _example_analysis_and_recommendation()
    ist = timezone(timedelta(hours=5, minutes=30))
    local_time = datetime(2026, 3, 4, 5, 6, 7, tzinfo=ist)
    report = build_report(analysis, recommendation, generated_at=local_time)
    assert report["timestamp"] == "2026-03-03T23:36:07Z"
    assert report_filename(local_time) == "bayesbench-report-20260303-233607Z.json"
    assert report_filename(datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)) == (
        "bayesbench-report-20260102-030405Z.json"
    )


def test_report_rejects_non_datetime_timestamp() -> None:
    analysis, recommendation = _example_analysis_and_recommendation()
    with pytest.raises(TypeError):
        build_report(analysis, recommendation, generated_at="2026-01-01")  # type: ignore[arg-type]


def test_report_uses_custom_prior_and_settings() -> None:
    data = raw(
        prior_alpha=2.5,
        prior_beta=4.0,
        confidence_threshold=0.9,
        rope_threshold=0.02,
        mc_samples=100_000,
        seed=77,
    )
    analysis = run_analysis(validate_inputs(data))
    recommendation = recommend(analysis)
    report = build_report(analysis, recommendation)
    assert report["prior"]["alpha"] == 2.5
    assert report["prior"]["beta"] == 4.0
    assert report["posteriors"]["A"]["alpha"] == pytest.approx(142.5)
    assert report["posteriors"]["A"]["beta"] == pytest.approx(1114.0)
    assert report["simulation"]["monte_carlo_samples_per_variant"] == 100_000
    assert report["simulation"]["total_posterior_samples"] == 200_000
    assert report["simulation"]["random_seed"] == 77
    assert report["recommendation"]["decision_confidence_threshold"] == 0.9
    assert report["recommendation"]["practical_equivalence_threshold"] == 0.02
    assert report["metrics"]["probability_practical_equivalence"] == pytest.approx(
        analysis.probability_practical_equivalence, abs=1e-9
    )


# --- V2 report schema, diagnostics, and Markdown export -------------------------


def test_report_v2_has_version_diagnostics_and_disabled_optional_sections() -> None:
    analysis, recommendation = _example_analysis_and_recommendation()
    report = build_report(analysis, recommendation)

    assert report["report_version"] == "2.0"
    assert report["application"]["version"] == "3.0.0"
    assert report["application"]["name"] == "BayesBench"
    assert report["prior_sensitivity"]["enabled"] is False
    assert report["decision_robustness"]["enabled"] is False

    diagnostics = report["monte_carlo_diagnostics"]
    assert diagnostics["available"] is True
    assert diagnostics["samples_per_variant"] == 200_000
    assert set(diagnostics["standard_errors"]) >= {
        "probability_b_better_than_a",
        "probability_a_better_than_b",
        "probability_exact_tie",
        "probability_practical_equivalence",
        "expected_regret_choose_a",
        "expected_regret_choose_b",
        "difference_mean",
    }
    assert diagnostics["standard_errors"]["probability_b_better_than_a"] == pytest.approx(
        analysis.diagnostics.se_probability_b_better, abs=1e-12
    )
    assert diagnostics["numerical_cross_check"]["reliable"] is True
    assert diagnostics["numerical_cross_check"]["probability_b_better_than_a"] == pytest.approx(
        analysis.diagnostics.numerical_check.probability_b_better, abs=1e-10
    )
    assert "not Bayesian posterior uncertainty" in diagnostics["interpretation"]

    rec = report["recommendation"]
    assert rec["model_assumptions"]
    assert rec["what_could_change"]
    assert "not proof" in " ".join(rec["uncertainty_considerations"]).lower()


def test_report_v2_serializes_prior_sensitivity_and_decision_robustness() -> None:
    inputs = validate_inputs(dict(EXAMPLE_INPUTS))
    analysis = run_analysis(inputs)
    recommendation = recommend(analysis)
    sensitivity = analyze_prior_sensitivity(inputs)
    robustness = evaluate_decision_robustness(analysis)
    report = build_report(
        analysis,
        recommendation,
        prior_sensitivity=sensitivity,
        decision_robustness=robustness,
    )

    sensitivity_report = report["prior_sensitivity"]
    assert sensitivity_report["enabled"] is True
    assert sensitivity_report["classification"] == "robust"
    assert len(sensitivity_report["scenarios"]) == 4
    assert sensitivity_report["scenarios"][-1]["is_user_prior"] is True
    assert sensitivity_report["scenarios"][-1]["is_main_analysis"] is True
    assert sensitivity_report["scenarios"][0]["posteriors"]["A"]["alpha"] == pytest.approx(141.0)
    assert sensitivity_report["scenarios"][0]["metrics"]["probability_b_better_than_a"] == pytest.approx(
        sensitivity.scenarios[0].analysis.probability_b_better, abs=1e-9
    )

    robustness_report = report["decision_robustness"]
    assert robustness_report["enabled"] is True
    assert robustness_report["tested_settings"] == robustness.tested_settings
    assert robustness_report["current_setting"]["action"] == robustness.current_action
    assert len(robustness_report["matrix"]) == len(robustness.thresholds)
    assert all(
        len(row["cells"]) == len(robustness.margins)
        for row in robustness_report["matrix"]
    )
    assert any(
        cell["is_current"]
        for row in robustness_report["matrix"]
        for cell in row["cells"]
    )

    parsed = json.loads(export_report_json(report))
    assert parsed == report
    assert "NaN" not in export_report_json(report)


def test_markdown_report_contains_all_v2_sections_and_values() -> None:
    inputs = validate_inputs(dict(EXAMPLE_INPUTS))
    analysis = run_analysis(inputs)
    recommendation = recommend(analysis)
    report = build_report(
        analysis,
        recommendation,
        prior_sensitivity=analyze_prior_sensitivity(inputs),
        decision_robustness=evaluate_decision_robustness(analysis),
    )
    markdown = build_markdown_report(report)

    assert markdown.startswith("# BayesBench Analysis Report")
    assert "## Recommendation" in markdown
    assert "## Experiment inputs" in markdown
    assert "## Prior and posterior results" in markdown
    assert "## Decision metrics" in markdown
    assert "## Monte Carlo diagnostics" in markdown
    assert "## Prior sensitivity analysis" in markdown
    assert "## Decision robustness analysis" in markdown
    assert "### Model assumptions" in markdown
    assert "### What could change this conclusion" in markdown
    assert "Beta(141, 1111)" in markdown
    assert "Choose B" in markdown
    assert "Robust across tested priors" in markdown
    assert "Your setting" not in markdown  # chart-only annotation
    assert "NaN" not in markdown
    assert export_report_markdown(report) == markdown
    assert markdown.endswith("\n")


def test_report_filename_supports_markdown_and_rejects_unknown_extension() -> None:
    moment = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    assert report_filename(moment, "json") == "bayesbench-report-20260304-050607Z.json"
    assert report_filename(moment, "md") == "bayesbench-report-20260304-050607Z.md"
    assert report_filename(moment, ".MD") == "bayesbench-report-20260304-050607Z.md"
    with pytest.raises(ValueError):
        report_filename(moment, "html")


def test_report_rejects_wrong_optional_result_types() -> None:
    analysis, recommendation = _example_analysis_and_recommendation()
    with pytest.raises(TypeError):
        build_report(analysis, recommendation, prior_sensitivity=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_report(analysis, recommendation, decision_robustness=object())  # type: ignore[arg-type]
