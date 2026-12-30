"""Joint simulation for independent binary experiments and A/B utility."""
from dataclasses import dataclass
from math import sqrt
from numbers import Real, Integral
import re

import numpy as np
from scipy.stats import binomtest

from bayes_engine import (MAX_SEED, MAX_VISITORS, BayesianAnalysis, PosteriorParameters,
                          PosteriorStats,
                          summarize_posterior, update_posterior)


def bounded(x: float, low: float, high: float, label: str, integer: bool = False) -> None:
    if (isinstance(x, bool) or not isinstance(x, Integral if integer else Real)
            or not low <= x <= high):
        kind = "an integer " if integer else "a "
        raise ValueError(f"{label} must be {kind}value between {low} and {high}.")


def prior_from_mean(mean: float, strength: float) -> PosteriorParameters:
    """Parameterize a Beta distribution by mean and prior effective count."""
    bounded(mean, 0, 1, "Prior mean")
    bounded(strength, .1, 2e6, "Effective sample size")
    return prior_shapes(mean * strength, (1 - mean) * strength)


def prior_shapes(alpha: float, beta: float) -> PosteriorParameters:
    for name, value in (("Alpha", alpha), ("Beta", beta)):
        bounded(value, .05, 1e6, name)
    return PosteriorParameters(float(alpha), float(beta))


def mc_interval(p: float, n: int) -> tuple[float, float]:
    """Exact 95% binomial bounds on the probability estimated by iid draws."""
    bounded(p, 0, 1, "Probability")
    bounded(n, 1, 2_000_000, "Draws", True)
    return tuple(map(float, binomtest(round(p * n), n).proportion_ci()))


@dataclass(frozen=True)
class Arm:
    name: str
    visitors: int
    conversions: int
    prior: PosteriorParameters = PosteriorParameters(1, 1)


@dataclass(frozen=True)
class Ranking:
    arm: Arm
    observed: float
    posterior: PosteriorParameters
    stats: PosteriorStats
    ranks: tuple[float, ...]
    regret: float
    best_interval: tuple[float, float]

    @property
    def best(self) -> float:
        return self.ranks[0]


@dataclass(frozen=True)
class Pair:
    superiority: float
    difference: float
    equivalence: float
    regret: float


@dataclass(frozen=True)
class Comparison:
    variants: tuple[Ranking, ...]
    matrix: tuple[tuple[Pair, ...], ...]
    draws: int
    seed: int
    rope: float
    tied_draws: int


def compare_arms(arms: tuple[Arm, ...], draws: int = 100_000,
                 seed: int = 42, rope: float = .01) -> Comparison:
    """Rank all arms in each joint draw. Row regret is loss from choosing row."""
    k = len(arms)
    bounded(k, 2, 10, "Variants", True)
    bounded(draws, 1_000, 2_000_000, "Draws", True)
    bounded(seed, 0, MAX_SEED, "Seed", True)
    bounded(rope, 0, np.nextafter(1., 0.), "ROPE")
    params = []
    for arm in arms:
        if not isinstance(arm.name, str) or not re.fullmatch(r"[\w][\w .-]{0,29}", arm.name.strip()) or arm.name != arm.name.strip():
            raise ValueError("Use 1–30 letters, digits, spaces, dots, underscores or hyphens. Start with a letter, digit or underscore.")
        a, b = arm.prior.alpha, arm.prior.beta
        prior_shapes(a, b)
        bounded(arm.visitors, 1, MAX_VISITORS, f"{arm.name} visitors", True)
        bounded(arm.conversions, 0, arm.visitors, f"{arm.name} conversions", True)
        params.append(update_posterior(a, b, arm.conversions, arm.visitors - arm.conversions))
    if len({arm.name.casefold() for arm in arms}) != k:
        raise ValueError("Use distinct variant names.")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(k + 1)]
    ranks = np.zeros((k, k), dtype=np.int64)
    wins = np.zeros_like(ranks)
    equivalent = np.zeros_like(ranks)
    loss = np.zeros((k, k))
    regret = np.zeros(k)
    ties = 0
    for start in range(0, draws, 32768):
        n = min(draws - start, 32768)
        # Use failure probabilities directly for high-rate arms to break rounded ties.
        high = [p.alpha > p.beta for p in params]
        raw = np.array([rng.beta(p.beta, p.alpha, n) if h else rng.beta(p.alpha, p.beta, n)
                        for rng, p, h in zip(streams, params, high)])
        rates = np.where(np.array(high)[:, None], 1 - raw, raw)
        better = np.zeros((k, n), dtype=np.int16)
        worst_loss = np.zeros((k, n))
        for i in range(k):
            for j in range(i):
                d = raw[j] - raw[i] if high[i] and high[j] else rates[i] - rates[j]
                pos, neg = d > 0, d < 0
                better[j] += pos
                better[i] += neg
                wins[i, j] += pos.sum()
                wins[j, i] += neg.sum()
                equivalent[i, j] += (np.abs(d) <= rope).sum()
                equivalent[j, i] = equivalent[i, j]
                for row, col, gap in ((i, j, -d), (j, i, d)):
                    loss[row, col] += np.maximum(0, gap).sum()
                    np.maximum(worst_loss[row], gap, out=worst_loss[row])
        regret += worst_loss.sum(axis=1)
        tied = better.sum(axis=0) != k * (k - 1) // 2
        ties += int(tied.sum())
        if tied.any():
            # Independent random priorities only within equal rank groups.
            keys = better[:, tied] + streams[-1].random((k, int(tied.sum())))
            better[:, tied] = keys.argsort(axis=0).argsort(axis=0)
        for i in range(k):
            ranks[i] += np.bincount(better[i], minlength=k)
    np.fill_diagonal(equivalent, draws)
    rows = tuple(Ranking(arm, arm.conversions / arm.visitors, p, summarize_posterior(p),
                         tuple(map(float, ranks[i] / draws)), float(regret[i] / draws),
                         mc_interval(float(ranks[i, 0] / draws), draws))
                 for i, (arm, p) in enumerate(zip(arms, params)))
    matrix = tuple(tuple(Pair(float(wins[i, j] / draws),
                              float((loss[j, i] - loss[i, j]) / draws),
                              float(equivalent[i, j] / draws), float(loss[i, j] / draws))
                         for j in range(k)) for i in range(k))
    return Comparison(rows, matrix, draws, seed, rope, ties)


@dataclass(frozen=True)
class Utility:
    minimum: float
    visitors: int
    value: float
    cost: float
    absolute: float
    relative_means: float | None
    improvement: float
    harm: float
    incremental: float
    loss_a: float
    loss_b: float
    evpi: float
    evpi_mcse: float
    preferred: str
    action: str


def utility(result: BayesianAnalysis, minimum: float, visitors: int,
            value: float, cost: float) -> Utility:
    """Linear net utility relative to A. Only deploying B incurs cost."""
    bounded(minimum, 0, 1, "Minimum effect")
    bounded(visitors, 1, 10**9, "Future visitors", True)
    bounded(value, 0, 1e9, "Conversion value")
    bounded(cost, 0, 1e15, "Implementation cost")
    a, b = result.variant_a, result.variant_b
    delta = result.difference_samples
    absolute = b.posterior_mean - a.posterior_mean
    relative = absolute / a.posterior_mean if a.credible_lower >= 1e-4 else None
    gain = float(np.mean(delta > minimum))
    harm = float(np.mean(delta < -minimum))
    scale = visitors * value
    expected = absolute * scale - cost
    net = delta * scale - cost
    loss_a, loss_b = np.maximum(net, 0), np.maximum(-net, 0)
    optimal_loss = loss_b if expected > 0 else loss_a
    threshold = result.inputs.confidence_threshold
    action = "Gather evidence"
    if result.probability_practical_equivalence >= threshold:
        action = "Practically equivalent"
    elif gain >= threshold and expected > 0:
        action = "Deploy B"
    elif harm >= threshold and expected < 0:
        action = "Keep A"
    if len(net) < 2:
        raise ValueError("Utility requires at least two draws.")
    return Utility(minimum, visitors, value, cost, absolute, relative, gain, harm,
                   expected, float(loss_a.mean()), float(loss_b.mean()),
                   float(optimal_loss.mean()), float(optimal_loss.std(ddof=1) / sqrt(len(net))),
                   "B" if expected > 0 else "A" if expected < 0 else "Tie", action)
