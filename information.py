"""Gross expected value of a fixed balanced A/B follow-up experiment."""
from dataclasses import dataclass
from math import sqrt

import numpy as np

from bayes_engine import BayesianAnalysis
from experiments import Utility, bounded


@dataclass(frozen=True)
class SampleInformation:
    per_arm: int
    simulations: int
    expected_value: float
    mcse: float
    switching_probability: float


def sample_information(result: BayesianAnalysis, decision: Utility,
                       per_arm: int, simulations: int = 50000) -> SampleInformation:
    """Average the conditional gain over retaining today's optimal fixed action.

    Future deployment traffic is separate from the follow-up sample. The
    conditional optimal net value uses updated means without inner simulation.
    """
    bounded(per_arm, 0, 10**8, "Follow-up visitors per arm", True)
    bounded(simulations, 1000, 500000, "Predictive draws", True)
    scale = decision.visitors * decision.value
    gain_now = (result.variant_b.posterior_mean - result.variant_a.posterior_mean) * scale - decision.cost
    if gain_now != decision.incremental:
        raise ValueError("Compute utility for this analysis before estimating EVSI.")
    streams = np.random.SeedSequence(result.inputs.seed).spawn(4)[2:]
    means = []
    for arm, stream in zip((result.variant_a, result.variant_b), streams):
        rng = np.random.default_rng(stream)
        a, b = arm.posterior_alpha, arm.posterior_beta
        successes = rng.binomial(per_arm, rng.beta(a, b, simulations))
        means.append((a + successes) / (a + b + per_arm))
    conditional = scale * (means[1] - means[0]) - decision.cost
    gain = np.maximum(-conditional if gain_now > 0 else conditional, 0)
    return SampleInformation(per_arm, simulations, float(gain.mean()),
                             float(gain.std(ddof=1) / sqrt(simulations)),
                             float(np.mean(gain > 0)))
