"""Run local, reproducible timing and seed checks with python benchmark.py."""
import statistics
import timeit
import tracemalloc

import numpy as np

from bayes_engine import AnalysisInputs, create_rng_pair, run_analysis
from experiments import Arm, compare_arms
from forecast import plan
from bayes_engine import PosteriorParameters
from sensitivity import analyze_prior_sensitivity


def measure(name, function, repeats=3):
    seconds = statistics.median(timeit.repeat(function, number=1, repeat=repeats))
    tracemalloc.start()
    function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"{name}: median {seconds:.4f}s, peak {peak / 2**20:.2f} MiB", flush=True)


def study(inputs: AnalysisInputs):
    result = run_analysis(inputs)
    a, b = result.variant_a, result.variant_b
    check = result.diagnostics.numerical_check
    if not check.reliable:
        raise ArithmeticError(check.note)
    estimates = []
    for seed in range(100):
        x, y = create_rng_pair(seed)
        estimates.append(np.mean(y.beta(b.posterior_alpha, b.posterior_beta, inputs.mc_samples)
                                 > x.beta(a.posterior_alpha, a.posterior_beta, inputs.mc_samples)))
    p = np.asarray(estimates)
    se = np.sqrt(p * (1-p) / inputs.mc_samples)
    z = (p - check.probability_b_better) / se
    print(check, flush=True)
    print("Seed 42", p[42], se[42], z[42], flush=True)
    print("Seeds 0-99: mean z, sample SD, count |z| > 1.96",
          z.mean(), z.std(ddof=1), (abs(z) > 1.96).sum(), flush=True)


if __name__ == "__main__":
    example = AnalysisInputs(1250,140,1230,185)
    study(example)
    measure("A/B and sensitivity", lambda: (run_analysis(example), analyze_prior_sensitivity(example)), 5)
    measure("A/B two million", lambda: run_analysis(AnalysisInputs(1250,140,1230,185,mc_samples=2000000)))
    arms = tuple(Arm(str(i),1000,110+i) for i in range(10))
    measure("10 arms x 200k", lambda: compare_arms(arms,200000))
    measure("Planning", lambda: plan(.1,.03,.01,(.5,.5),2000,30,PosteriorParameters(1,1)))
