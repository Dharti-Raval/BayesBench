import numpy as np
import pytest
from scipy.stats import betabinom

from bayes_engine import AnalysisInputs, run_analysis
from experiments import utility
from information import sample_information


@pytest.mark.parametrize("n,cost", [(0,0), (1,0), (8,10), (12,0), (6,1000)])
def test_evsi_vs_enumeration(n, cost):
    r = run_analysis(AnalysisInputs(4,2,5,3))
    u = utility(r,.01,100,2,cost)
    s = sample_information(r,u,n)
    k = np.arange(n+1)
    joint = np.outer(betabinom.pmf(k,n,3,3), betabinom.pmf(k,n,4,3))
    net = 200*((4+k)/(7+n) - (3+k[:,None])/(6+n)) - cost
    exact = (joint * np.maximum(0,net)).sum() - max(0,u.incremental)
    assert s.expected_value == pytest.approx(exact, abs=6*s.mcse + 1e-10)
    assert 0 <= s.expected_value <= u.evpi + 6*(u.evpi_mcse + s.mcse)
    assert sample_information(r,u,n) == s


def test_invalid_follow_up():
    result = run_analysis(AnalysisInputs(10,1,10,2))
    u = utility(result, .1, 100, 1, 0)
    with pytest.raises(ValueError):
        sample_information(result,u,-1)
