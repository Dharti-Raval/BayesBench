"""Beta-binomial prediction and fixed-scenario experiment design."""
from dataclasses import dataclass, field

import numpy as np
from scipy.special import betaincinv, logsumexp

from bayes_engine import PosteriorParameters, MAX_SEED, MAX_VISITORS, MAX_PRIOR_PARAMETER
from experiments import bounded, prior_shapes, mc_interval


@dataclass(frozen=True)
class Prediction:
    mean: float
    lower: int
    upper: int
    at_least: float
    pmf: np.ndarray = field(repr=False, compare=False)


def predict(params: PosteriorParameters, trials: int, target: int) -> Prediction:
    """Normalize adjacent mass ratios in log space, then sum the requested tail."""
    bounded(trials, 1, 100_000, "Future visitors", True)
    bounded(target, 0, trials, "Target", True)
    a, b = params.alpha, params.beta
    for x in (a, b):
        bounded(x, .05, MAX_VISITORS + MAX_PRIOR_PARAMETER, "Beta shape")
    k = np.arange(trials, dtype=float)
    log_ratio = (np.log(trials - k) - np.log(k + 1)
                 + np.log(a + k) - np.log(b + (trials - 1 - k)))
    log_mass = np.r_[0., np.cumsum(log_ratio)]
    pmf = np.exp(log_mass - logsumexp(log_mass))
    pmf /= pmf.sum()
    lo, hi = np.searchsorted(pmf.cumsum(), [.025, .975])
    pmf.flags.writeable = False
    return Prediction(trials * a / (a + b), int(lo), int(hi),
                      min(1., float(pmf[target:].sum())) if target else 1., pmf)


@dataclass(frozen=True)
class Look:
    day: int
    visitors: tuple[int, ...]
    expected_conversions: tuple[float, ...]
    mean_posterior_sd: tuple[float, ...]
    decision_by_day: float
    mc_bounds: tuple[float, float]


@dataclass(frozen=True)
class Plan:
    looks: tuple[Look, ...]
    expected_days: float
    expected_conversions_at_stop: float


def plan(baseline: float, uplift: float, minimum: float, allocation: tuple[float, ...],
         traffic: int, days: int, prior: PosteriorParameters, threshold: float = .95,
         simulations: int = 2000, seed: int = 42) -> Plan:
    """Simulate cumulative binomial paths under fixed rates, checking at up to ten looks."""
    bounded(baseline, 0, 1, "Baseline")
    bounded(uplift, -1, 1, "Absolute uplift")
    bounded(baseline + uplift, 0, 1, "Challenger rate")
    bounded(minimum, 0, 1, "Minimum effect")
    bounded(traffic, 1, 1_000_000, "Daily visitors", True)
    bounded(days, 1, 365, "Duration", True)
    bounded(threshold, .51, .9999, "Threshold")
    bounded(simulations, 100, 10_000, "Simulations", True)
    bounded(seed, 0, MAX_SEED, "Seed", True)
    prior_shapes(prior.alpha, prior.beta)
    k = len(allocation)
    bounded(k, 2, 10, "Variants", True)
    for weight in allocation:
        bounded(weight, 1e-6, 1, "Allocation")
    if abs(sum(allocation) - 1) > 1e-10:
        raise ValueError("Allocation shares must sum to one.")
    # Largest remainder allocation repeated each day ensures monotone cumulative counts.
    ideal = np.asarray(allocation) * traffic
    daily = np.floor(ideal).astype(int)
    daily[np.argsort(daily - ideal, kind="stable")[:traffic - daily.sum()]] += 1
    if min(daily) == 0:
        raise ValueError("Allocate at least one visitor per arm per day.")
    rng = np.random.default_rng(seed)
    rates = np.array([baseline] + [baseline + uplift] * (k - 1))
    successes = np.zeros((simulations, k), dtype=np.int64)
    stopped = np.zeros(simulations, dtype=bool)
    duration = np.full(simulations, days)
    conversions = np.zeros(simulations)
    previous = 0
    looks = []
    tail = (1 - threshold) / k
    for day in np.linspace(1, days, min(days, 10), dtype=int):
        n = daily * day
        batch = rng.binomial(daily * (day - previous), rates, size=successes.shape)
        conversions[~stopped] += batch[~stopped].sum(axis=1)
        successes += batch
        previous = day
        a, b = prior.alpha + successes, prior.beta + (n - successes)
        mean = a / (a + b)
        sd = np.sqrt(mean * (1 - mean) / (a + b + 1))
        upper = betaincinv(a[:, 0], b[:, 0], 1 - tail)
        lower = betaincinv(a[:, 1:], b[:, 1:], tail)
        if not np.isfinite(upper).all() or not np.isfinite(lower).all():
            raise ValueError("Unable to resolve planning quantiles.")
        passed = lower.max(axis=1) > upper + minimum
        duration[passed & ~stopped] = day
        stopped |= passed
        chance = float(stopped.mean())
        looks.append(Look(int(day), tuple(map(int, n)), tuple(map(float, n * rates)),
                          tuple(map(float, sd.mean(axis=0))), chance,
                          mc_interval(chance, simulations)))
    return Plan(tuple(looks), float(duration.mean()), float(conversions.mean()))
