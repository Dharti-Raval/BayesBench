"""Independent references, identities and validation of the research workflows."""
import csv
import json
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest
from scipy.stats import betabinom, beta

from bayes_engine import (AnalysisInputs, PosteriorParameters as Beta, run_analysis,
                          numerical_probability_cross_check, update_posterior)
from experiments import Arm, compare_arms, mc_interval, prior_from_mean, utility
from forecast import plan, predict
from research_charts import matrix_plot, predictive_plot, prior_plot
from research_reports import comparison_report, comparison_markdown, csv_summary
from sequential import evolution
from utils import export_report_json
from visualizations import posterior_distribution_chart


@pytest.mark.parametrize("a,b", [(1,1), (.05, .05), (2,17), (41,9), (500, 1000)])
@pytest.mark.parametrize("n", [1, 73, 300])
def test_forecast_vs_scipy(a,b,n):
    dist = betabinom(n, a, b)
    pred = predict(Beta(a,b), n, n//2)
    support = np.arange(n+1)
    np.testing.assert_allclose(pred.pmf, dist.pmf(support), atol=2e-10)
    assert pred.at_least == pytest.approx(dist.sf(n//2-1), abs=2e-10)
    assert pred.mean == pytest.approx(dist.mean())
    assert pred.lower == dist.ppf(.025)
    assert pred.upper == dist.ppf(.975)
    assert sum(predictive_plot(pred.pmf).data[0].y) == pytest.approx(1)


def test_forecast_extreme():
    p = predict(Beta(1e9, .05), 100000, 100000)
    assert p.at_least > .9999
    assert p.pmf.sum() == pytest.approx(1)
    assert np.dot(p.pmf, np.arange(100001)) == pytest.approx(p.mean)


@pytest.mark.parametrize("k", [2, 3, 5, 10])
def test_joint_symmetry(k):
    arms = tuple(Arm(str(i), 20, 5) for i in range(k))
    result = compare_arms(arms, 40000)
    ranks = np.array([x.ranks for x in result.variants])
    np.testing.assert_allclose(ranks.sum(0), 1)
    np.testing.assert_allclose(ranks.sum(1), 1)
    np.testing.assert_allclose(ranks, 1/k, atol=6*np.sqrt((1-1/k)/k/40000))
    for i, row in enumerate(result.matrix):
        assert result.variants[i].regret >= 0
        for j, pair in enumerate(row):
            reverse = result.matrix[j][i]
            assert pair.difference == pytest.approx(reverse.regret - pair.regret)
            assert pair.equivalence == reverse.equivalence
            assert pair.superiority + reverse.superiority == (1 if i != j else 0)
            assert pair.regret >= 0
    assert compare_arms(arms, 40000) == result


def test_compare_ab_and_exchange():
    arms = (Arm("One", 100, 10), Arm("Two", 150, 21))
    r = compare_arms(arms, 100000)
    s = compare_arms(arms[::-1], 100000)
    ab = run_analysis(AnalysisInputs(100,10,150,21,mc_samples=100000))
    assert r.variants[1].best == ab.probability_b_better
    assert r.variants[1].regret == pytest.approx(ab.expected_regret_b)
    assert s.variants[0].best == pytest.approx(r.variants[1].best, abs=.015)
    assert r.matrix[1][0].equivalence == ab.probability_practical_equivalence
    assert matrix_plot(r).data[0].z[1][0] == r.variants[1].best
    assert matrix_plot(r,True).data[0].z[0][0] == r.variants[0].best


def test_joint_known_solution():
    # Beta(2,1) vs two Beta(1,2) arms. Integral of 2x (2x-x²)^2 is 11/15.
    arms = (Arm("A",1,1), Arm("B",1,0), Arm("C",1,0))
    r = compare_arms(arms, 100000)
    assert r.variants[0].best == pytest.approx(11/15, abs=.008)
    assert r.matrix[0][1].superiority == pytest.approx(5/6, abs=.008)
    report = json.loads(export_report_json(comparison_report(r)))
    rows = list(csv.DictReader(StringIO(csv_summary(report["results"]["summary"]))))
    assert rows[0]["variant"] == "A"
    assert float(rows[0]["best"]) == r.variants[0].best
    assert "Seed 42" in comparison_markdown(report)


def test_individual_prior():
    r = compare_arms((Arm("A", 2,1), Arm("B", 2,1, Beta(1000,1))))
    assert r.variants[1].best > .999
    assert r.variants[1].posterior == Beta(1001,2)


@pytest.mark.parametrize("arm", [Arm("A",2,0), Arm("X",1,2), Arm("=formula",2,1),
                                 Arm("B",3,1,Beta(np.nan, 1)), Arm(" ",1,0)])
def test_bad_arms(arm):
    with pytest.raises(ValueError):
        compare_arms((Arm("A", 1,1),arm))


@pytest.mark.parametrize("params", [(1e9,.05,1e9,.05), (1e8,1e8,1e8,1e8), (.05,1e9,.05,1e9)])
def test_boundary_symmetry(params):
    check = numerical_probability_cross_check(*params)
    assert check.reliable, check.note
    assert check.probability_b_better == pytest.approx(.5, abs=1e-6)


def test_near_one_precision():
    result = run_analysis(AnalysisInputs(10**9,10**9,10**9,10**9,1,.05))
    assert result.probability_equal == 0
    assert result.probability_b_better == pytest.approx(.5, abs=.007)
    fig = posterior_distribution_chart(result)
    assert np.isfinite(fig.data[0].y).all()
    assert np.isfinite(fig.layout.yaxis.range).all()


def test_nonfinite_quadrature(monkeypatch):
    monkeypatch.setattr("bayes_engine.betainc", lambda *args: np.nan)
    assert not numerical_probability_cross_check(1,2,3,4).reliable


def test_rare_bounds():
    assert 0 < mc_interval(0, 100000)[1] < .00004
    assert .99996 < mc_interval(1, 100000)[0] < 1


@pytest.mark.parametrize("counts", [(-1,1), (True,1), (1.2,2)])
def test_update_bounds(counts):
    with pytest.raises(ValueError):
        update_posterior(1,1,*counts)


def test_evpi_by_perfect_decision():
    r = run_analysis(AnalysisInputs(300,60,300,66))
    for cost in (0, 25, 10000):
        u = utility(r, .02, 500, 2., cost)
        net = r.difference_samples * 1000 - cost
        perfect = np.maximum(net, 0).mean()
        assert u.loss_a == pytest.approx(perfect)
        assert u.incremental == pytest.approx(6000/302 - cost)
        assert u.evpi == pytest.approx(perfect - max(0,net.mean()))
        assert u.evpi >= 0
        assert u.improvement == np.mean(r.difference_samples > .02)
        assert u.harm == np.mean(r.difference_samples < -.02)
    assert u.evpi == 0 and u.loss_b > 9000


def test_mean_prior_and_rare_ratio():
    p = prior_from_mean(.2,10)
    assert p == Beta(2,8)
    assert len(prior_plot(p, Beta(3,10)).data) == 2
    r = run_analysis(AnalysisInputs(100000,0,100000,300))
    u = utility(r,.001,100,1,0)
    assert u.relative_means is None
    assert u.action == "Practically equivalent"
    narrow = run_analysis(replace(r.inputs, rope_threshold=.0005))
    assert utility(narrow,.001,100,1,0).action == "Deploy B"


def test_plan_extremes():
    r = plan(0, 1, .1, (.2,.3,.5), 1000, 30, Beta(1,1))
    assert r.looks[0].visitors == (200,300,500)
    assert r.looks[0].expected_conversions == (0,300,500)
    assert r.expected_conversions_at_stop == 800
    assert r.expected_days == 1
    assert r.looks[0].decision_by_day == 1
    assert r.looks[0].mean_posterior_sd[0] == pytest.approx(beta.std(1,201))
    f = plan(1,-1,0,(.5,.5),100,12,Beta(1,1))
    assert f.expected_days == 12 and f.looks[-1].decision_by_day == 0


def test_plan_paths():
    args = (.1,.04,.01,(.5,.5),1000,30,Beta(1,1))
    r = plan(*args)
    assert r == plan(*args)
    assert np.all(np.diff([x.decision_by_day for x in r.looks]) >= 0)
    assert 1 < r.expected_days < 30
    assert r.looks[-1].mean_posterior_sd[0] < r.looks[0].mean_posterior_sd[0]


def test_sequential_accumulation():
    x = AnalysisInputs(5,1,5,1,mc_samples=10000)
    r = evolution(x, [(0,0,50,40),(95,0,45,40)])
    assert r[-1].superiority_b == run_analysis(replace(x,visitors_a=100,visitors_b=100,
                                                        conversions_b=81)).probability_b_better
    assert r[0].action != r[-1].action
    assert r[-1].visitors == 200


@pytest.mark.parametrize("fn,args", [
    (predict,(Beta(-1,1),1,1)), (predict,(Beta(1,1),4,5)),
    (plan,(.3,.9,.1,(.5,.5),100,3,Beta(1,1))),
    (plan,(.3,.2,.1,(.5,.4),100,3,Beta(1,1))),
    (prior_from_mean,(0.,10)), (prior_from_mean,(np.inf,10)),
    (evolution,(AnalysisInputs(10,1,10,1),[(1,2,1,1)])),
    (compare_arms,((Arm("A",2,1),),)), (mc_interval,(np.nan,10))])
def test_validation(fn,args):
    with pytest.raises(ValueError):
        fn(*args)
