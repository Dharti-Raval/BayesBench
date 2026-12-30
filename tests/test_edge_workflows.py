"""Boundary regressions for reports, simulations and charts."""
import numpy as np
import pytest

from bayes_engine import AnalysisInputs, run_analysis
from decision_engine import recommend
from experiments import Arm, compare_arms, utility
from research_charts import ranking_plot
from utils import build_report
from visualizations import posterior_distribution_chart, credible_interval_chart


def test_rare_report_warning_and_bounds():
    r = run_analysis(AnalysisInputs(10000,0,10000,9999,mc_samples=10000))
    diag = build_report(r,recommend(r))["monte_carlo_diagnostics"]
    assert diag["warnings"]
    assert 0 < diag["mc_intervals"]["A higher"][1] < .001


def test_concentrated_chart_resolves_both_peaks():
    r = run_analysis(AnalysisInputs(10**9,100000000,10**9,900000000,mc_samples=10000))
    for theme in ("light","dark"):
        fig = posterior_distribution_chart(r,theme)
        assert min(max(trace.y) for trace in fig.data[:2]) > 10000
        assert len(credible_interval_chart(r,theme).data) >= 2


def test_best_chart_and_extreme_regret():
    result = compare_arms((Arm("0",10**9,0),Arm("1",10**9,10**9)), draws=1000)
    bar = ranking_plot(result).data[0]
    assert list(bar.x) == [0,1]
    assert result.variants[0].regret > .9999
    assert bar.error_x.array[0] > 0


@pytest.mark.parametrize("kw", [{"seed":-1},{"rope":np.nan},{"rope":1},{"draws":10**9}])
def test_joint_resource_and_parameter_bounds(kw):
    with pytest.raises(ValueError):
        compare_arms((Arm("A",1,0),Arm("B",1,1)),**kw)


@pytest.mark.parametrize("args", [(.1,0,1,0),(.1,1,np.inf,0),(.1,1,1,-1),(-1,10,1,1)])
def test_bad_utility(args):
    with pytest.raises(ValueError):
        utility(run_analysis(AnalysisInputs(1,0,1,1,mc_samples=1000)),*args)
