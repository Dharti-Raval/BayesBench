"""Mathematical core for BayesBench.

This module implements the Beta-Binomial model for two independent variants,
analytical posterior summaries, reproducible Monte Carlo sampling, sample-based
decision metrics, Monte Carlo standard errors, and an independent SciPy
numerical cross-check of the probability of superiority.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import betainc, betaincinv
from scipy.stats import beta as beta_distribution

DEFAULT_CREDIBLE_LEVEL = 0.95
MAX_PRIOR_PARAMETER = 1_000_000.0
MIN_PRIOR_PARAMETER = 0.05
MAX_VISITORS = 1_000_000_000
MAX_SEED = 2**32 - 1

# Fixed probability breakpoints for the probability-integral-transform
# quadrature. They keep the adaptive integrator efficient when posterior
# distributions are very narrow or have singular endpoint densities.
_PIT_BREAKPOINTS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
_QUAD_EPSABS = 1e-10
_QUAD_EPSREL = 1e-8
_NUMERICAL_TOLERANCE = 1e-5

NUMERICAL_INTEGRATION_METHOD = (
    "SciPy adaptive quadrature (scipy.integrate.quad) on the "
    "probability-integral transform: P(pB > pA) = integral_0^1 F_A(F_B^-1(u)) du, "
    "checked against the independent complement integral "
    "P(pA > pB) = integral_0^1 F_B(F_A^-1(u)) du."
)
NUMERICAL_NOT_COMPUTED_NOTE = (
    "Numerical cross-check was not computed for this secondary scenario. "
    "Monte Carlo diagnostics remain available."
)


@dataclass(frozen=True)
class AnalysisInputs:
    """Validated inputs for one Bayesian A/B analysis."""

    visitors_a: int
    conversions_a: int
    visitors_b: int
    conversions_b: int
    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    mc_samples: int = 200_000
    confidence_threshold: float = 0.95
    rope_threshold: float = 0.01
    seed: int = 42


@dataclass(frozen=True)
class PosteriorParameters:
    """Parameters of a Beta posterior distribution."""

    alpha: float
    beta: float


@dataclass(frozen=True)
class PosteriorStats:
    """Analytical summary statistics for a Beta posterior."""

    mean: float
    median: float
    sd: float
    credible_lower: float
    credible_upper: float
    credible_level: float


@dataclass(frozen=True)
class DifferenceSummary:
    """Monte Carlo summary of the difference pB - pA."""

    mean: float
    median: float
    sd: float
    credible_lower: float
    credible_upper: float


@dataclass(frozen=True)
class SampleComparison:
    """Decision metrics calculated from paired posterior samples."""

    probability_b_better: float
    probability_a_better: float
    probability_equal: float
    probability_practical_equivalence: float
    expected_regret_a: float
    expected_regret_b: float
    difference: DifferenceSummary


@dataclass(frozen=True)
class NumericalCrossCheck:
    """Independent quadrature estimate of P(pB > pA) and its reliability."""

    probability_b_better: float | None
    probability_a_better: float | None
    complement_sum: float | None
    estimated_abs_error: float | None
    reliable: bool
    method: str
    note: str


@dataclass(frozen=True)
class MonteCarloDiagnostics:
    """Monte Carlo standard errors for sample-based estimates.

    These quantify numerical approximation error from finite simulation draws.
    They are not Bayesian posterior uncertainty.
    """

    samples_per_variant: int
    se_probability_b_better: float
    se_probability_a_better: float
    se_probability_equal: float
    se_probability_practical_equivalence: float
    se_expected_regret_a: float
    se_expected_regret_b: float
    se_difference_mean: float
    numerical_check: NumericalCrossCheck


@dataclass(frozen=True)
class VariantResult:
    """Observed data and posterior summary for one variant."""

    name: str
    visitors: int
    conversions: int
    failures: int
    observed_rate: float
    posterior_alpha: float
    posterior_beta: float
    posterior_mean: float
    posterior_median: float
    posterior_sd: float
    credible_lower: float
    credible_upper: float


@dataclass(frozen=True)
class BayesianAnalysis:
    """Complete result of a Bayesian A/B analysis."""

    inputs: AnalysisInputs
    variant_a: VariantResult
    variant_b: VariantResult
    probability_b_better: float
    probability_a_better: float
    probability_equal: float
    probability_practical_equivalence: float
    expected_regret_a: float
    expected_regret_b: float
    difference: DifferenceSummary
    credible_level: float
    difference_samples: np.ndarray = field(repr=False, compare=False)
    diagnostics: MonteCarloDiagnostics | None = None


def update_posterior(
    prior_alpha: float,
    prior_beta: float,
    conversions: int,
    failures: int,
) -> PosteriorParameters:
    """Return the Beta posterior parameters after observing binary data.

    For p ~ Beta(alpha, beta) and s successes in n trials with f = n - s,
    the posterior is Beta(alpha + s, beta + f).
    """

    for shape in (prior_alpha, prior_beta):
        if isinstance(shape, bool) or not isinstance(shape, Real) or not (0 < shape < float("inf")):
            raise ValueError("Prior shapes must be positive and finite.")
    for count in (conversions, failures):
        if isinstance(count, bool) or not isinstance(count, Integral) or not 0 <= count <= MAX_VISITORS:
            raise ValueError("Counts must be nonnegative integers within the visitor limit.")
    return PosteriorParameters(
        alpha=float(prior_alpha) + int(conversions),
        beta=float(prior_beta) + int(failures),
    )


def summarize_posterior(
    params: PosteriorParameters,
    credible_level: float = DEFAULT_CREDIBLE_LEVEL,
) -> PosteriorStats:
    """Calculate exact summary statistics for a Beta posterior."""

    if not (isfinite(credible_level) and 0.0 < credible_level < 1.0):
        raise ValueError("credible_level must be between 0 and 1.")

    alpha = float(params.alpha)
    beta = float(params.beta)
    if not (isfinite(alpha) and isfinite(beta)) or alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Posterior parameters must be finite and positive.")

    total = alpha + beta
    if not isfinite(total) or total > 2 * (MAX_VISITORS + MAX_PRIOR_PARAMETER):
        raise ValueError("Posterior concentration outside supported range.")
    mean = alpha / total
    median = float(beta_distribution.median(alpha, beta))
    sd = sqrt(alpha * beta / (total * total * (total + 1.0)))

    tail_probability = (1.0 - credible_level) / 2.0
    lower, upper = beta_distribution.ppf(
        [tail_probability, 1.0 - tail_probability], alpha, beta
    )

    if not 0 <= lower <= median <= upper <= 1 or not isfinite(sd):
        raise ValueError("Unable to resolve Beta quantiles.")
    return PosteriorStats(
        mean=float(mean),
        median=median,
        sd=float(sd),
        credible_lower=float(lower),
        credible_upper=float(upper),
        credible_level=float(credible_level),
    )


def draw_posterior_samples(
    params: PosteriorParameters,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw independent samples from a Beta posterior using a given RNG."""

    if not (isfinite(params.alpha) and isfinite(params.beta)) or params.alpha <= 0.0 or params.beta <= 0.0:
        raise ValueError("Posterior parameters must be finite and positive.")
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples > 2_000_000:
        raise ValueError("Use an integer sample count up to 2,000,000.")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    return rng.beta(params.alpha, params.beta, size=n_samples)


def create_rng_pair(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Create two independent, reproducible generators from one seed.

    SeedSequence.spawn gives variant A and variant B separate streams. As a
    result, the draws for A do not depend on the inputs or posterior of B.
    """

    children = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(children[0]), np.random.default_rng(children[1])


def _validate_rope_threshold(rope_threshold: float) -> float:
    try:
        rope = float(rope_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("rope_threshold must be a finite non-negative number.") from exc
    if not isfinite(rope) or rope < 0.0:
        raise ValueError("rope_threshold must be a finite non-negative number.")
    return rope


def compare_samples(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    rope_threshold: float,
    credible_level: float = DEFAULT_CREDIBLE_LEVEL,
) -> SampleComparison:
    """Calculate probabilities, expected regret, and difference summaries.

    Parameters
    ----------
    samples_a, samples_b:
        Paired posterior draws for variants A and B. Pairing here means that
        row i of each array belongs to the same Monte Carlo replicate.
    rope_threshold:
        Half-width of the region of practical equivalence (ROPE), in absolute
        conversion-rate units. A difference is practically equivalent when
        |pB - pA| <= rope_threshold. Must be finite and non-negative.
    credible_level:
        Central credible level for the difference interval.
    """

    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("samples_a and samples_b must be 1-D arrays of equal length.")
    if a.size == 0:
        raise ValueError("At least one posterior sample is required.")

    if not all(np.all((0 <= x) & (x <= 1)) for x in (a, b)):
        raise ValueError("Posterior draws must be finite probabilities.")
    difference = b - a
    return _summarize_difference(difference, rope_threshold, credible_level)


def _summarize_difference(
    difference: np.ndarray,
    rope_threshold: float,
    credible_level: float,
) -> SampleComparison:
    """Summarize pB - pA draws. Shared by run_analysis and compare_samples."""

    if not (isfinite(credible_level) and 0.0 < credible_level < 1.0):
        raise ValueError("credible_level must be between 0 and 1.")
    rope = _validate_rope_threshold(rope_threshold)
    difference = np.asarray(difference, dtype=np.float64)
    if difference.ndim != 1:
        raise ValueError("Posterior difference draws must be one-dimensional.")
    if not np.all(np.isfinite(difference)):
        raise ValueError("Posterior samples must be finite.")

    n = int(difference.size)
    if n == 0:
        raise ValueError("At least one posterior sample is required.")

    # Strict comparisons keep the exact-tie event separate from both
    # superiority events, so the three probabilities sum to one.
    b_better_count = int(np.count_nonzero(difference > 0.0))
    a_better_count = int(np.count_nonzero(difference < 0.0))
    equal_count = n - b_better_count - a_better_count

    probability_b_better = b_better_count / n
    probability_a_better = a_better_count / n
    probability_equal = equal_count / n

    # The ROPE event is inclusive: |pB - pA| <= threshold.
    rope_count = int(np.count_nonzero(np.abs(difference) <= rope))
    probability_rope = rope_count / n

    # Regret(A) = E[max(pB - pA, 0)]; Regret(B) = E[max(pA - pB, 0)].
    expected_regret_a = float(np.mean(np.maximum(difference, 0.0)))
    expected_regret_b = float(np.mean(np.maximum(-difference, 0.0)))

    tail_probability = (1.0 - credible_level) / 2.0
    lower, median, upper = np.quantile(
        difference, [tail_probability, 0.5, 1.0 - tail_probability]
    )
    sd = float(np.std(difference, ddof=1)) if n > 1 else 0.0

    return SampleComparison(
        probability_b_better=float(probability_b_better),
        probability_a_better=float(probability_a_better),
        probability_equal=float(probability_equal),
        probability_practical_equivalence=float(probability_rope),
        expected_regret_a=max(0.0, expected_regret_a),
        expected_regret_b=max(0.0, expected_regret_b),
        difference=DifferenceSummary(
            mean=float(np.mean(difference)),
            median=float(median),
            sd=sd,
            credible_lower=float(lower),
            credible_upper=float(upper),
        ),
    )


# --- Independent numerical cross-check ----------------------------------------


def _quadrature_probability_first_greater(
    alpha_first: float,
    beta_first: float,
    alpha_second: float,
    beta_second: float,
) -> tuple[float, float, list[str]]:
    """Compute P(X_first > X_second) by adaptive quadrature on the PIT scale.

    With U ~ Uniform(0, 1) and X_first = F_first^-1(U):
        E[F_second(X_first)] = P(X_second < X_first) = P(X_first > X_second).

    The integrand is bounded in [0, 1], which makes it well behaved even when
    the original Beta densities are singular or extremely concentrated.
    """

    def integrand(u: float) -> float:
        if u <= 0.0 or u >= 1.0:
            return 0.0
        x = float(betaincinv(alpha_first, beta_first, u))
        if not isfinite(x):
            raise ArithmeticError("Nonfinite Beta quantile")
        if x < 0.0:
            x = 0.0
        elif x > 1.0:
            x = 1.0
        value = float(betainc(alpha_second, beta_second, x))
        if not isfinite(value):
            raise ArithmeticError("Nonfinite Beta CDF")
        return min(1.0, max(0.0, value))

    # Resolve sharp transitions when the second distribution is much narrower.
    knots = betaincinv(alpha_second, beta_second, [0.001, 0.5, 0.999])
    mapped = betainc(alpha_first, beta_first, knots)
    if not np.isfinite(mapped).all():
        raise ArithmeticError("Invalid integration knots")
    edges = sorted({0.0, *_PIT_BREAKPOINTS, 1.0,
                    *(float(u) for u in mapped if 1e-13 < u < 1 - 1e-13)})
    total = 0.0
    total_error = 0.0
    issues: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for low, high in zip(edges[:-1], edges[1:]):
            value, error = quad(
                integrand,
                low,
                high,
                epsabs=_QUAD_EPSABS,
                epsrel=_QUAD_EPSREL,
                limit=200,
            )
            total += float(value)
            total_error += float(error)
        for warning_record in caught:
            if issubclass(warning_record.category, (IntegrationWarning, RuntimeWarning)):
                message = str(warning_record.message).strip().splitlines()[0]
                if message and message not in issues:
                    issues.append(message)
    return total, total_error, issues


def numerical_probability_cross_check(
    alpha_a: float,
    beta_a: float,
    alpha_b: float,
    beta_b: float,
) -> NumericalCrossCheck:
    """Independently estimate P(pB > pA) with SciPy adaptive quadrature.

    Returns a ``NumericalCrossCheck`` with a reliability flag. If quadrature
    warns, fails, or the two complementary integrals do not sum to one within
    tolerance, the result is marked unreliable and the note explains why.
    Callers should then fall back to Monte Carlo diagnostics and identity
    checks (the three comparison probabilities sum to one; regret difference
    equals the mean difference).
    """

    for name, value in (
        ("alpha_a", alpha_a),
        ("beta_a", beta_a),
        ("alpha_b", alpha_b),
        ("beta_b", beta_b),
    ):
        if not (isfinite(float(value)) and float(value) > 0.0):
            raise ValueError(f"{name} must be finite and positive.")

    # If both distributions cluster at one, compare failure rates in reverse.
    if alpha_a > beta_a and alpha_b > beta_b:
        alpha_a, beta_a, alpha_b, beta_b = beta_b, alpha_b, beta_a, alpha_a
    method = NUMERICAL_INTEGRATION_METHOD
    try:
        p_ba, err_ba, issues_ba = _quadrature_probability_first_greater(
            float(alpha_b), float(beta_b), float(alpha_a), float(beta_a)
        )
        p_ab, err_ab, issues_ab = _quadrature_probability_first_greater(
            float(alpha_a), float(beta_a), float(alpha_b), float(beta_b)
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        return NumericalCrossCheck(
            probability_b_better=None,
            probability_a_better=None,
            complement_sum=None,
            estimated_abs_error=None,
            reliable=False,
            method=method,
            note=(
                f"Numerical integration could not run ({type(exc).__name__}). "
                "Use Monte Carlo standard errors and identity checks instead."
            ),
        )

    raw_values = (p_ba, p_ab, err_ba, err_ab)
    finite_values = all(isfinite(value) for value in raw_values)
    in_range = (
        -1e-6 <= p_ba <= 1.0 + 1e-6
        and -1e-6 <= p_ab <= 1.0 + 1e-6
        and err_ba >= 0.0
        and err_ab >= 0.0
    )
    if not finite_values or not in_range:
        return NumericalCrossCheck(
            probability_b_better=None,
            probability_a_better=None,
            complement_sum=None,
            estimated_abs_error=None,
            reliable=False,
            method=method,
            note=(
                "Numerical integration returned non-finite or out-of-range values "
                "for these posterior parameters. Use Monte Carlo standard errors "
                "and identity checks instead."
            ),
        )

    p_ba = min(1.0, max(0.0, p_ba))
    p_ab = min(1.0, max(0.0, p_ab))
    total_error = err_ba + err_ab
    complement_sum = p_ba + p_ab
    issues = issues_ba + issues_ab
    consistent = abs(complement_sum - 1.0) <= _NUMERICAL_TOLERANCE
    accurate = total_error <= _NUMERICAL_TOLERANCE

    if issues or not consistent or not accurate:
        reasons: list[str] = []
        if issues:
            reasons.append("adaptive quadrature reported a convergence warning")
        if not consistent:
            reasons.append("the complementary integrals did not sum to 1 within tolerance")
        if not accurate:
            reasons.append("the estimated integration error exceeded tolerance")
        return NumericalCrossCheck(
            probability_b_better=p_ba,
            probability_a_better=p_ab,
            complement_sum=complement_sum,
            estimated_abs_error=total_error,
            reliable=False,
            method=method,
            note=(
                "Numerical cross-check was not reliable: "
                + "; ".join(reasons)
                + ". Use Monte Carlo standard errors and identity checks instead."
            ),
        )

    return NumericalCrossCheck(
        probability_b_better=p_ba,
        probability_a_better=p_ab,
        complement_sum=complement_sum,
        estimated_abs_error=total_error,
        reliable=True,
        method=method,
        note=(
            "Adaptive quadrature converged, and the complementary integrals "
            "summed to 1 within "
            f"{_NUMERICAL_TOLERANCE:.0e} (estimated absolute error "
            f"{total_error:.2e}). " + ("Extreme tails may be unresolved at this absolute tolerance."
                                       if min(p_ab, p_ba) < _NUMERICAL_TOLERANCE else "")
        ),
    )


# --- Monte Carlo diagnostics ---------------------------------------------------


def _proportion_standard_error(probability: float, n: int) -> float:
    """Wald Monte Carlo standard error sqrt(p_hat * (1 - p_hat) / N)."""

    p = min(1.0, max(0.0, float(probability)))
    return float(sqrt(max(0.0, p * (1.0 - p)) / n))


def _sample_mean_standard_error(contributions: np.ndarray) -> float:
    """Standard error of a sample mean: sample SD / sqrt(N)."""

    n = int(contributions.size)
    if n < 2:
        return 0.0
    return float(np.std(contributions, ddof=1) / sqrt(n))


def _build_diagnostics(
    difference: np.ndarray,
    comparison: SampleComparison,
    *,
    alpha_a: float,
    beta_a: float,
    alpha_b: float,
    beta_b: float,
    include_numerical_check: bool,
) -> MonteCarloDiagnostics:
    n = int(difference.size)
    positive = np.maximum(difference, 0.0)
    negative = np.maximum(-difference, 0.0)

    if include_numerical_check:
        numerical = numerical_probability_cross_check(alpha_a, beta_a, alpha_b, beta_b)
    else:
        numerical = NumericalCrossCheck(
            probability_b_better=None,
            probability_a_better=None,
            complement_sum=None,
            estimated_abs_error=None,
            reliable=False,
            method=NUMERICAL_INTEGRATION_METHOD,
            note=NUMERICAL_NOT_COMPUTED_NOTE,
        )

    return MonteCarloDiagnostics(
        samples_per_variant=n,
        se_probability_b_better=_proportion_standard_error(
            comparison.probability_b_better, n
        ),
        se_probability_a_better=_proportion_standard_error(
            comparison.probability_a_better, n
        ),
        se_probability_equal=_proportion_standard_error(
            comparison.probability_equal, n
        ),
        se_probability_practical_equivalence=_proportion_standard_error(
            comparison.probability_practical_equivalence, n
        ),
        se_expected_regret_a=_sample_mean_standard_error(positive),
        se_expected_regret_b=_sample_mean_standard_error(negative),
        se_difference_mean=_sample_mean_standard_error(difference),
        numerical_check=numerical,
    )


# --- Analysis pipeline ---------------------------------------------------------


def _validate_analysis_inputs(inputs: AnalysisInputs) -> None:
    """Defensive core validation for programmatic callers of run_analysis.

    The dashboard and ``utils.validate_inputs`` collect every user-facing
    validation error. This guard prevents invalid statistical inputs from
    silently producing results when the engine is called directly.
    """

    if not isinstance(inputs, AnalysisInputs):
        raise TypeError("inputs must be an AnalysisInputs instance.")

    for label, visitors, conversions in (
        ("Variant A", inputs.visitors_a, inputs.conversions_a),
        ("Variant B", inputs.visitors_b, inputs.conversions_b),
    ):
        if isinstance(visitors, bool) or not isinstance(visitors, Integral):
            raise ValueError(f"{label} visitors must be a whole number.")
        if isinstance(conversions, bool) or not isinstance(conversions, Integral):
            raise ValueError(f"{label} conversions must be a whole number.")
        if visitors < 1 or visitors > MAX_VISITORS:
            raise ValueError(
                f"{label} visitors must be between 1 and {MAX_VISITORS:,}."
            )
        if conversions < 0 or conversions > visitors:
            raise ValueError(
                f"{label} conversions must be between 0 and visitors."
            )

    for name, value in (
        ("prior_alpha", inputs.prior_alpha),
        ("prior_beta", inputs.prior_beta),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number.")
        numeric = float(value)
        if not isfinite(numeric):
            raise ValueError(f"{name} must be finite.")
        if not (MIN_PRIOR_PARAMETER <= numeric <= MAX_PRIOR_PARAMETER):
            raise ValueError(
                f"{name} must be between {MIN_PRIOR_PARAMETER:g} and "
                f"{MAX_PRIOR_PARAMETER:,.0f}."
            )

    if isinstance(inputs.mc_samples, bool) or not isinstance(inputs.mc_samples, Integral):
        raise ValueError("mc_samples must be a whole number.")
    if inputs.mc_samples > 2_000_000:
        raise ValueError("At most 2,000,000 draws per variant.")
    if inputs.mc_samples < 1:
        raise ValueError("mc_samples must be at least 1.")

    confidence = inputs.confidence_threshold
    if isinstance(confidence, bool) or not isinstance(confidence, Real):
        raise ValueError("confidence_threshold must be a number.")
    if not (isfinite(float(confidence)) and 0.5 < float(confidence) < 1.0):
        raise ValueError("confidence_threshold must be greater than 0.5 and less than 1.")

    rope = inputs.rope_threshold
    if isinstance(rope, bool) or not isinstance(rope, Real):
        raise ValueError("rope_threshold must be a number.")
    if not (isfinite(float(rope)) and 0.0 <= float(rope) < 1.0):
        raise ValueError("rope_threshold must be at least 0 and less than 1.")

    if isinstance(inputs.seed, bool) or not isinstance(inputs.seed, Integral):
        raise ValueError("seed must be a whole number.")
    if not (0 <= inputs.seed <= MAX_SEED):
        raise ValueError(f"seed must be between 0 and {MAX_SEED:,}.")


def _build_variant(
    name: str,
    visitors: int,
    conversions: int,
    params: PosteriorParameters,
    stats: PosteriorStats,
) -> VariantResult:
    failures = visitors - conversions
    return VariantResult(
        name=name,
        visitors=visitors,
        conversions=conversions,
        failures=failures,
        observed_rate=float(conversions / visitors),
        posterior_alpha=params.alpha,
        posterior_beta=params.beta,
        posterior_mean=stats.mean,
        posterior_median=stats.median,
        posterior_sd=stats.sd,
        credible_lower=stats.credible_lower,
        credible_upper=stats.credible_upper,
    )


def run_analysis(
    inputs: AnalysisInputs,
    *,
    include_numerical_check: bool = True,
) -> BayesianAnalysis:
    """Run the complete Bayesian analysis for validated inputs.

    Parameters
    ----------
    inputs:
        Analysis configuration. The engine rejects invalid statistical inputs
        with ``ValueError`` even when called directly without the dashboard.
    include_numerical_check:
        Compute the independent SciPy quadrature cross-check. Disable only for
        secondary scenarios (such as prior sensitivity rows) where the check is
        not needed.
    """

    _validate_analysis_inputs(inputs)

    failures_a = inputs.visitors_a - inputs.conversions_a
    failures_b = inputs.visitors_b - inputs.conversions_b

    params_a = update_posterior(
        inputs.prior_alpha, inputs.prior_beta, inputs.conversions_a, failures_a
    )
    params_b = update_posterior(
        inputs.prior_alpha, inputs.prior_beta, inputs.conversions_b, failures_b
    )
    stats_a = summarize_posterior(params_a, DEFAULT_CREDIBLE_LEVEL)
    stats_b = summarize_posterior(params_b, DEFAULT_CREDIBLE_LEVEL)

    rng_a, rng_b = create_rng_pair(inputs.seed)
    reflect = params_a.alpha > params_a.beta and params_b.alpha > params_b.beta
    if reflect:
        params_a = PosteriorParameters(params_a.beta, params_a.alpha)
        params_b = PosteriorParameters(params_b.beta, params_b.alpha)
    difference_samples = draw_posterior_samples(params_b, inputs.mc_samples, rng_b)
    difference_samples -= draw_posterior_samples(params_a, inputs.mc_samples, rng_a)
    if reflect:
        difference_samples *= -1
        params_a = PosteriorParameters(params_a.beta, params_a.alpha)
        params_b = PosteriorParameters(params_b.beta, params_b.alpha)
    difference_samples.flags.writeable = False

    comparison = _summarize_difference(
        difference_samples, inputs.rope_threshold, DEFAULT_CREDIBLE_LEVEL
    )
    diagnostics = _build_diagnostics(
        difference_samples,
        comparison,
        alpha_a=params_a.alpha,
        beta_a=params_a.beta,
        alpha_b=params_b.alpha,
        beta_b=params_b.beta,
        include_numerical_check=include_numerical_check,
    )

    return BayesianAnalysis(
        inputs=inputs,
        variant_a=_build_variant(
            "A", inputs.visitors_a, inputs.conversions_a, params_a, stats_a
        ),
        variant_b=_build_variant(
            "B", inputs.visitors_b, inputs.conversions_b, params_b, stats_b
        ),
        probability_b_better=comparison.probability_b_better,
        probability_a_better=comparison.probability_a_better,
        probability_equal=comparison.probability_equal,
        probability_practical_equivalence=(
            comparison.probability_practical_equivalence
        ),
        expected_regret_a=comparison.expected_regret_a,
        expected_regret_b=comparison.expected_regret_b,
        difference=comparison.difference,
        credible_level=DEFAULT_CREDIBLE_LEVEL,
        difference_samples=difference_samples,
        diagnostics=diagnostics,
    )
