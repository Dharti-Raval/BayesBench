"""Recompute A/B evidence from cumulative totals, using the prior once."""
from dataclasses import dataclass, replace

from bayes_engine import AnalysisInputs, run_analysis
from decision_engine import recommend
from experiments import bounded


@dataclass(frozen=True)
class Evidence:
    visitors: int
    superiority_b: float
    equivalence: float
    action: str


def evolution(initial: AnalysisInputs, batches: list[tuple[int, int, int, int]]) -> list[Evidence]:
    bounded(len(batches), 0, 20, "Additional batches", True)
    current = initial
    history = []
    for batch in [None, *batches]:
        if batch is not None:
            na, sa, nb, sb = batch
            for n, s in ((na, sa), (nb, sb)):
                bounded(n, 0, 10**9, "Batch visitors", True)
                bounded(s, 0, n, "Batch successes", True)
            if na + nb == 0:
                raise ValueError("Empty batch.")
            current = replace(current, visitors_a=current.visitors_a + na,
                              conversions_a=current.conversions_a + sa,
                              visitors_b=current.visitors_b + nb,
                              conversions_b=current.conversions_b + sb)
        result = run_analysis(current, include_numerical_check=False)
        history.append(Evidence(current.visitors_a + current.visitors_b,
                                result.probability_b_better,
                                result.probability_practical_equivalence,
                                recommend(result).title))
    return history
