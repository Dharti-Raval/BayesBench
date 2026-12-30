"""Tests for the Beta-Binomial engine and Monte Carlo comparison metrics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import beta as beta_distribution

from bayes_engine import (
    DEFAULT_CREDIBLE_LEVEL,
    AnalysisInputs,
    PosteriorParameters,
    compare_samples,
    numerical_probability_cross_check,
    run_analysis,
    summarize_posterior,
    update_posterior,
)


def make_inputs(**overrides: object) -> AnalysisInputs:
    values: dict[str, object] = {
        "visitors_a": 1_250,
        "conversions_a": 140,
        "visitors_b": 1_230,
        "conversions_b": 185,
        "prior_alpha": 1.0,
        "prior_beta": 1.0,
        "mc_samples": 100_000,
        "confidence_threshold": 0.95,
        "rope_threshold": 0.01,
        "seed": 42,
    }
    values.update(overrides)
    return AnalysisInputs(**values)  # type: ignore[arg-type]


# 1. Correct posterior parameter updates ---------------------------------------


def test_update_posterior_adds_successes_and_failures() -> None:
    posterior = update_posterior(prior_alpha=2.0, prior_beta=3.0, conversions=30, failures=70)
    assert posterior == PosteriorParameters(alpha=32.0, beta=73.0)


@pytest.mark.parametrize(
    ("prior_alpha", "prior_beta", "conversions", "failures", "expected"),
    [
        (1.0, 1.0, 0, 1, (1.0, 2.0)),
        (1.0, 1.0, 1, 0, (2.0, 1.0)),
        (2.5, 4.5, 10, 90, (12.5, 94.5)),
        (0.5, 0.5, 25, 75, (25.5, 75.5)),
        (100.0, 200.0, 0, 0, (100.0, 200.0)),
    ],
)
def test_update_posterior_various_counts(
    prior_alpha: float,
    prior_beta: float,
    conversions: int,
    failures: int,
    expected: tuple[float, float],
) -> None:
    posterior = update_posterior(prior_alpha, prior_beta, conversions, failures)
    assert posterior.alpha == pytest.approx(expected[0])
    assert posterior.beta == pytest.approx(expected[1])


def test_run_analysis_updates_both_posteriors_from_inputs() -> None:
    inputs = make_inputs(
        visitors_a=1_000,
        conversions_a=120,
        visitors_b=800,
        conversions_b=140,
        prior_alpha=2.5,
        prior_beta=4.5,
    )
    analysis = run_analysis(inputs)

    assert analysis.variant_a.failures == 880
    assert analysis.variant_a.posterior_alpha == pytest.approx(122.5)
    assert analysis.variant_a.posterior_beta == pytest.approx(884.5)
    assert analysis.variant_a.observed_rate == pytest.approx(0.12)

    assert analysis.variant_b.failures == 660
    assert analysis.variant_b.posterior_alpha == pytest.approx(142.5)
    assert analysis.variant_b.posterior_beta == pytest.approx(664.5)
    assert analysis.variant_b.observed_rate == pytest.approx(0.175)


# 2. Correct posterior mean ----------------------------------------------------


def test_posterior_mean_matches_closed_form() -> None:
    prior_alpha, prior_beta = 2.0, 3.0
    conversions, visitors = 30, 100
    failures = visitors - conversions
    posterior = update_posterior(prior_alpha, prior_beta, conversions, failures)
    stats = summarize_posterior(posterior)

    expected_mean = (prior_alpha + conversions) / (prior_alpha + prior_beta + visitors)
    assert expected_mean == pytest.approx(32.0 / 105.0)
    assert stats.mean == pytest.approx(expected_mean, abs=1e-15)

    analysis = run_analysis(
        make_inputs(
            visitors_a=visitors,
            conversions_a=conversions,
            visitors_b=visitors,
            conversions_b=visitors - conversions,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
        )
    )
    assert analysis.variant_a.posterior_mean == pytest.approx(expected_mean, abs=1e-15)
    assert analysis.variant_b.posterior_mean == pytest.approx(
        (prior_alpha + failures) / (prior_alpha + prior_beta + visitors), abs=1e-15
    )


def test_posterior_median_sd_and_interval_match_scipy() -> None:
    params = PosteriorParameters(alpha=12.0, beta=30.0)
    stats = summarize_posterior(params)

    expected_median = float(beta_distribution.ppf(0.5, 12.0, 30.0))
    expected_sd = float(np.sqrt(12.0 * 30.0 / (42.0**2 * 43.0)))
    expected_lower, expected_upper = beta_distribution.ppf([0.025, 0.975], 12.0, 30.0)

    assert stats.median == pytest.approx(expected_median, abs=1e-12)
    assert stats.sd == pytest.approx(expected_sd, abs=1e-15)
    assert stats.credible_lower == pytest.approx(expected_lower, abs=1e-12)
    assert stats.credible_upper == pytest.approx(expected_upper, abs=1e-12)
    assert stats.credible_level == DEFAULT_CREDIBLE_LEVEL


def test_summarize_posterior_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        summarize_posterior(PosteriorParameters(0.0, 1.0))
    with pytest.raises(ValueError):
        summarize_posterior(PosteriorParameters(1.0, -1.0))
    for level in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(ValueError):
            summarize_posterior(PosteriorParameters(1.0, 1.0), credible_level=level)


# 3. Credible interval validity ------------------------------------------------


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [(0.5, 0.5), (1.0, 1.0), (12.0, 30.0), (141.0, 1111.0), (186.0, 1046.0), (1000.0, 2000.0)],
)
def test_credible_interval_is_ordered_bounded_and_has_95_percent_mass(alpha: float, beta: float) -> None:
    stats = summarize_posterior(PosteriorParameters(alpha, beta))
    assert 0.0 <= stats.credible_lower < stats.median < stats.credible_upper <= 1.0
    assert stats.credible_lower < stats.mean < stats.credible_upper
    interval_mass = beta_distribution.cdf(stats.credible_upper, alpha, beta) - beta_distribution.cdf(
        stats.credible_lower, alpha, beta
    )
    assert interval_mass == pytest.approx(0.95, abs=1e-10)


def test_run_analysis_reports_credible_interval_for_each_variant() -> None:
    analysis = run_analysis(make_inputs(seed=5))
    for variant in (analysis.variant_a, analysis.variant_b):
        assert 0.0 <= variant.credible_lower < variant.posterior_median < variant.credible_upper <= 1.0
        assert variant.credible_lower < variant.posterior_mean < variant.credible_upper
        mass = beta_distribution.cdf(variant.credible_upper, variant.posterior_alpha, variant.posterior_beta) - beta_distribution.cdf(
            variant.credible_lower, variant.posterior_alpha, variant.posterior_beta
        )
        assert mass == pytest.approx(0.95, abs=1e-10)
        assert analysis.credible_level == 0.95


def test_zero_conversions_and_all_conversions_are_valid_posteriors() -> None:
    inputs = make_inputs(
        visitors_a=50,
        conversions_a=0,
        visitors_b=50,
        conversions_b=50,
        prior_alpha=2.0,
        prior_beta=3.0,
    )
    analysis = run_analysis(inputs)

    assert analysis.variant_a.posterior_alpha == pytest.approx(2.0)
    assert analysis.variant_a.posterior_beta == pytest.approx(53.0)
    assert analysis.variant_a.observed_rate == 0.0
    assert analysis.variant_a.credible_lower >= 0.0
    assert analysis.variant_a.credible_upper < 0.2

    assert analysis.variant_b.posterior_alpha == pytest.approx(52.0)
    assert analysis.variant_b.posterior_beta == pytest.approx(3.0)
    assert analysis.variant_b.observed_rate == 1.0
    assert analysis.variant_b.credible_lower > 0.8
    assert analysis.variant_b.credible_upper <= 1.0
    assert analysis.probability_b_better == pytest.approx(1.0, abs=1e-12)


# 4. Monte Carlo reproducibility -----------------------------------------------


def test_monte_carlo_is_reproducible_with_same_seed() -> None:
    inputs = make_inputs(seed=1234, mc_samples=100_000)
    first = run_analysis(inputs)
    second = run_analysis(inputs)

    assert first.difference_samples.shape == (100_000,)
    np.testing.assert_array_equal(first.difference_samples, second.difference_samples)
    assert first.probability_b_better == second.probability_b_better
    assert first.probability_a_better == second.probability_a_better
    assert first.probability_equal == second.probability_equal
    assert first.probability_practical_equivalence == second.probability_practical_equivalence
    assert first.expected_regret_a == second.expected_regret_a
    assert first.expected_regret_b == second.expected_regret_b
    assert first.difference == second.difference


def test_different_seeds_change_monte_carlo_draws() -> None:
    first = run_analysis(make_inputs(seed=1234, mc_samples=100_000))
    second = run_analysis(make_inputs(seed=4321, mc_samples=100_000))

    assert not np.array_equal(first.difference_samples, second.difference_samples)
    assert first.difference.mean == pytest.approx(second.difference.mean, abs=0.003)
    assert first.probability_b_better == pytest.approx(second.probability_b_better, abs=0.01)


def test_difference_summary_matches_samples() -> None:
    analysis = run_analysis(make_inputs(seed=99, mc_samples=100_000))
    diff = analysis.difference_samples
    assert analysis.difference.mean == pytest.approx(float(np.mean(diff)), abs=1e-15)
    assert analysis.difference.median == pytest.approx(float(np.median(diff)), abs=1e-15)
    assert analysis.difference.sd == pytest.approx(float(np.std(diff, ddof=1)), abs=1e-15)
    lower, upper = np.quantile(diff, [0.025, 0.975])
    assert analysis.difference.credible_lower == pytest.approx(float(lower), abs=1e-15)
    assert analysis.difference.credible_upper == pytest.approx(float(upper), abs=1e-15)
    assert analysis.difference.credible_lower < analysis.difference.credible_upper


# 5. Probabilities within [0, 1] and 6. equality handled separately -------------


@pytest.mark.parametrize(
    ("conversions_a", "conversions_b", "rope"),
    [(0, 0, 0.0), (140, 185, 0.01), (185, 140, 0.05), (120, 122, 0.2), (1250, 0, 0.001)],
)
def test_probabilities_are_bounded_and_sum_to_one(
    conversions_a: int, conversions_b: int, rope: float
) -> None:
    analysis = run_analysis(
        make_inputs(
            conversions_a=conversions_a,
            conversions_b=conversions_b,
            rope_threshold=rope,
            mc_samples=100_000,
        )
    )
    probabilities = [
        analysis.probability_b_better,
        analysis.probability_a_better,
        analysis.probability_equal,
        analysis.probability_practical_equivalence,
    ]
    for probability in probabilities:
        assert 0.0 <= probability <= 1.0
    assert (
        analysis.probability_a_better
        + analysis.probability_b_better
        + analysis.probability_equal
    ) == pytest.approx(1.0, abs=1e-12)
    assert analysis.probability_practical_equivalence >= analysis.probability_equal


def test_exact_ties_are_counted_separately_from_either_superiority_event() -> None:
    samples_a = np.array([0.10, 0.20, 0.30, 0.40])
    samples_b = np.array([0.10, 0.30, 0.30, 0.50])
    comparison = compare_samples(samples_a, samples_b, rope_threshold=0.05)

    assert comparison.probability_b_better == pytest.approx(0.5)
    assert comparison.probability_a_better == pytest.approx(0.0)
    assert comparison.probability_equal == pytest.approx(0.5)
    assert (
        comparison.probability_b_better
        + comparison.probability_a_better
        + comparison.probability_equal
    ) == pytest.approx(1.0)
    # |diff| <= 0.05 only for the two exact ties.
    assert comparison.probability_practical_equivalence == pytest.approx(0.5)
    assert comparison.expected_regret_a == pytest.approx(0.05)
    assert comparison.expected_regret_b == pytest.approx(0.0)


def test_compare_samples_with_negative_differences_and_rope() -> None:
    samples_a = np.array([0.40, 0.25, 0.20, 0.10])
    samples_b = np.array([0.20, 0.20, 0.20, 0.20])
    # diff = pB - pA = [-0.20, -0.05, 0.00, +0.10]
    comparison = compare_samples(samples_a, samples_b, rope_threshold=0.05)

    assert comparison.probability_b_better == pytest.approx(0.25)
    assert comparison.probability_a_better == pytest.approx(0.50)
    assert comparison.probability_equal == pytest.approx(0.25)
    assert comparison.probability_practical_equivalence == pytest.approx(0.50)
    assert comparison.expected_regret_a == pytest.approx(0.025)
    assert comparison.expected_regret_b == pytest.approx(0.0625)
    assert (
        comparison.expected_regret_a - comparison.expected_regret_b
    ) == pytest.approx(comparison.difference.mean)


def test_zero_rope_probability_equals_exact_tie_probability() -> None:
    samples_a = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
    samples_b = np.array([0.10, 0.20, 0.25, 0.45, 0.40])
    comparison = compare_samples(samples_a, samples_b, rope_threshold=0.0)

    assert comparison.probability_equal == pytest.approx(0.4)
    assert comparison.probability_practical_equivalence == comparison.probability_equal


def test_probability_b_better_matches_numerical_integration() -> None:
    alpha_a, beta_a = update_posterior(1.0, 1.0, 28, 72).alpha, update_posterior(1.0, 1.0, 28, 72).beta
    alpha_b, beta_b = update_posterior(1.0, 1.0, 38, 62).alpha, update_posterior(1.0, 1.0, 38, 62).beta

    # P(pB > pA) = integral of f_B(x) * F_A(x) dx over the unit interval.
    exact_probability, _ = quad(
        lambda x: beta_distribution.pdf(x, alpha_b, beta_b)
        * beta_distribution.cdf(x, alpha_a, beta_a),
        0.0,
        1.0,
        epsabs=1e-12,
        epsrel=1e-12,
    )

    analysis = run_analysis(
        make_inputs(
            visitors_a=100,
            conversions_a=28,
            visitors_b=100,
            conversions_b=38,
            mc_samples=400_000,
            seed=2024,
        )
    )
    assert analysis.probability_b_better == pytest.approx(exact_probability, abs=0.0025)


# 7. Expected regret is nonnegative --------------------------------------------


@pytest.mark.parametrize(
    ("conversions_a", "conversions_b", "rope"),
    [(140, 185, 0.01), (185, 140, 0.01), (150, 150, 0.01), (0, 0, 0.0), (1250, 1230, 0.05)],
)
def test_expected_regret_is_nonnegative_and_consistent_with_mean(
    conversions_a: int, conversions_b: int, rope: float
) -> None:
    analysis = run_analysis(
        make_inputs(conversions_a=conversions_a, conversions_b=conversions_b, rope_threshold=rope)
    )
    assert analysis.expected_regret_a >= 0.0
    assert analysis.expected_regret_b >= 0.0
    # E[max(d, 0)] - E[max(-d, 0)] = E[d].
    assert (
        analysis.expected_regret_a - analysis.expected_regret_b
    ) == pytest.approx(analysis.difference.mean, abs=1e-15)


def test_expected_regret_matches_direct_sample_calculation() -> None:
    analysis = run_analysis(make_inputs(seed=11, mc_samples=100_000))
    diff = analysis.difference_samples
    assert analysis.expected_regret_a == pytest.approx(float(np.mean(np.maximum(diff, 0.0))), abs=1e-15)
    assert analysis.expected_regret_b == pytest.approx(float(np.mean(np.maximum(-diff, 0.0))), abs=1e-15)
    assert analysis.expected_regret_a > analysis.expected_regret_b
    assert analysis.probability_b_better > 0.95


# 8. Identical posterior distributions produce balanced probabilities ----------


def test_identical_posterior_distributions_produce_approximately_equal_superiority_probabilities() -> None:
    inputs = make_inputs(
        visitors_a=1_200,
        conversions_a=150,
        visitors_b=1_200,
        conversions_b=150,
        mc_samples=300_000,
        seed=7,
    )
    analysis = run_analysis(inputs)

    assert analysis.variant_a.posterior_alpha == analysis.variant_b.posterior_alpha
    assert analysis.variant_a.posterior_beta == analysis.variant_b.posterior_beta

    assert analysis.probability_b_better == pytest.approx(0.5, abs=0.005)
    assert analysis.probability_a_better == pytest.approx(0.5, abs=0.005)
    assert analysis.probability_b_better == pytest.approx(analysis.probability_a_better, abs=0.005)
    assert analysis.expected_regret_a == pytest.approx(analysis.expected_regret_b, abs=0.0005)


# 9. Numerical stability for extreme valid counts ------------------------------


def test_large_counts_are_numerically_stable() -> None:
    inputs = make_inputs(
        visitors_a=1_000_000_000,
        conversions_a=120_000_000,
        visitors_b=1_000_000_000,
        conversions_b=125_000_000,
        mc_samples=100_000,
        seed=42,
    )
    analysis = run_analysis(inputs)

    assert analysis.variant_a.posterior_alpha == pytest.approx(120_000_001.0)
    assert analysis.variant_a.posterior_beta == pytest.approx(880_000_001.0)
    assert analysis.variant_b.posterior_alpha == pytest.approx(125_000_001.0)
    assert analysis.variant_b.posterior_beta == pytest.approx(875_000_001.0)

    values = [
        analysis.variant_a.posterior_mean,
        analysis.variant_a.posterior_median,
        analysis.variant_a.posterior_sd,
        analysis.variant_a.credible_lower,
        analysis.variant_a.credible_upper,
        analysis.variant_b.posterior_mean,
        analysis.variant_b.posterior_median,
        analysis.variant_b.posterior_sd,
        analysis.variant_b.credible_lower,
        analysis.variant_b.credible_upper,
        analysis.probability_b_better,
        analysis.probability_a_better,
        analysis.probability_equal,
        analysis.probability_practical_equivalence,
        analysis.expected_regret_a,
        analysis.expected_regret_b,
        analysis.difference.mean,
        analysis.difference.median,
        analysis.difference.sd,
        analysis.difference.credible_lower,
        analysis.difference.credible_upper,
    ]
    assert all(np.isfinite(value) for value in values)
    for variant in (analysis.variant_a, analysis.variant_b):
        assert 0.0 <= variant.credible_lower < variant.posterior_mean < variant.credible_upper <= 1.0
    assert analysis.probability_b_better == pytest.approx(1.0, abs=1e-6)


def test_compare_samples_rejects_mismatched_or_empty_arrays() -> None:
    with pytest.raises(ValueError):
        compare_samples(np.array([0.1, 0.2]), np.array([0.1]), rope_threshold=0.01)
    with pytest.raises(ValueError):
        compare_samples(np.array([]), np.array([]), rope_threshold=0.01)
    with pytest.raises(ValueError):
        compare_samples(np.array([[0.1]]), np.array([[0.2]]), rope_threshold=0.01)


# 10. Independent numerical cross-validation and Monte Carlo diagnostics ---------


def test_numerical_cross_check_matches_direct_quadrature() -> None:
    cases = (
        (141.0, 1111.0, 186.0, 1046.0),
        (3.0, 9.0, 9.0, 21.0),
        (151.0, 1051.0, 151.0, 1051.0),
        (1001.0, 9000.0, 1002.0, 9000.0),
    )
    for alpha_a, beta_a, alpha_b, beta_b in cases:
        result = numerical_probability_cross_check(alpha_a, beta_a, alpha_b, beta_b)
        assert result.reliable
        assert result.probability_b_better is not None
        assert result.probability_a_better is not None
        assert result.complement_sum == pytest.approx(1.0, abs=1e-6)

        direct, _ = quad(
            lambda x: beta_distribution.pdf(x, alpha_b, beta_b)
            * beta_distribution.cdf(x, alpha_a, beta_a),
            0.0,
            1.0,
            epsabs=1e-12,
            epsrel=1e-12,
            limit=500,
        )
        assert result.probability_b_better == pytest.approx(direct, abs=1e-6)


def test_numerical_cross_check_handles_extreme_beta_shapes() -> None:
    cases = (
        (0.5, 1.5, 1.5, 0.5),
        (0.05, 1.05, 1.05, 0.05),
        (120_000_001.0, 880_000_001.0, 125_000_001.0, 875_000_001.0),
        (1_000_010.0, 1_000_010.0, 1_000_010.0, 1_000_000.0),
    )
    for params in cases:
        result = numerical_probability_cross_check(*params)
        assert result.reliable, result.note
        assert result.probability_b_better is not None
        assert 0.0 <= result.probability_b_better <= 1.0
        assert result.complement_sum == pytest.approx(1.0, abs=1e-5)


def test_numerical_cross_check_marks_inconsistent_quadrature_unreliable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_quad(*args: object, **kwargs: object) -> tuple[float, float]:
        return 0.0, 0.0

    monkeypatch.setattr("bayes_engine.quad", fake_quad)
    result = numerical_probability_cross_check(2.0, 3.0, 4.0, 5.0)
    assert not result.reliable
    assert "complementary integrals" in result.note
    assert "Monte Carlo standard errors" in result.note


def test_run_analysis_attaches_mcse_and_reliable_numerical_check() -> None:
    analysis = run_analysis(make_inputs(mc_samples=100_000, seed=2024))
    diagnostics = analysis.diagnostics
    assert diagnostics is not None
    assert diagnostics.samples_per_variant == 100_000

    n = 100_000
    expected_se_b = np.sqrt(
        analysis.probability_b_better * (1.0 - analysis.probability_b_better) / n
    )
    expected_se_a = np.sqrt(
        analysis.probability_a_better * (1.0 - analysis.probability_a_better) / n
    )
    expected_se_rope = np.sqrt(
        analysis.probability_practical_equivalence
        * (1.0 - analysis.probability_practical_equivalence)
        / n
    )
    assert diagnostics.se_probability_b_better == pytest.approx(expected_se_b, abs=1e-15)
    assert diagnostics.se_probability_a_better == pytest.approx(expected_se_a, abs=1e-15)
    assert diagnostics.se_probability_practical_equivalence == pytest.approx(
        expected_se_rope, abs=1e-15
    )

    diff = analysis.difference_samples
    expected_regret_se_a = float(
        np.std(np.maximum(diff, 0.0), ddof=1) / np.sqrt(n)
    )
    expected_regret_se_b = float(
        np.std(np.maximum(-diff, 0.0), ddof=1) / np.sqrt(n)
    )
    assert diagnostics.se_expected_regret_a == pytest.approx(
        expected_regret_se_a, abs=1e-15
    )
    assert diagnostics.se_expected_regret_b == pytest.approx(
        expected_regret_se_b, abs=1e-15
    )
    assert diagnostics.se_expected_regret_a >= 0.0
    assert diagnostics.se_expected_regret_b >= 0.0

    numerical = diagnostics.numerical_check
    assert numerical.reliable
    assert numerical.probability_b_better is not None
    assert abs(
        analysis.probability_b_better - numerical.probability_b_better
    ) <= 5.0 * diagnostics.se_probability_b_better + 1e-12


def test_run_analysis_can_skip_numerical_check_for_secondary_scenarios() -> None:
    analysis = run_analysis(
        make_inputs(mc_samples=100_000),
        include_numerical_check=False,
    )
    assert analysis.diagnostics is not None
    assert not analysis.diagnostics.numerical_check.reliable
    assert "not computed" in analysis.diagnostics.numerical_check.note
    assert analysis.diagnostics.se_probability_b_better > 0.0


def test_mcse_is_zero_when_probability_estimate_is_at_a_boundary() -> None:
    analysis = run_analysis(
        make_inputs(
            visitors_a=1_250,
            conversions_a=0,
            visitors_b=1_230,
            conversions_b=185,
            mc_samples=100_000,
        )
    )
    assert analysis.probability_b_better == 1.0
    assert analysis.diagnostics is not None
    assert analysis.diagnostics.se_probability_b_better == 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"visitors_a": 0},
        {"visitors_a": 1, "conversions_a": 2},
        {"prior_alpha": 0.0},
        {"prior_beta": float("nan")},
        {"mc_samples": 0},
        {"confidence_threshold": 0.5},
        {"rope_threshold": -0.01},
        {"seed": -1},
    ],
)
def test_run_analysis_rejects_invalid_programmatic_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        run_analysis(make_inputs(**overrides))


def test_compare_samples_rejects_negative_rope() -> None:
    with pytest.raises(ValueError, match="rope_threshold"):
        compare_samples(np.array([0.1, 0.2]), np.array([0.2, 0.3]), rope_threshold=-0.01)


def test_summarize_posterior_rejects_nonfinite_parameters() -> None:
    for params in (
        PosteriorParameters(float("inf"), 1.0),
        PosteriorParameters(1.0, float("nan")),
    ):
        with pytest.raises(ValueError):
            summarize_posterior(params)
