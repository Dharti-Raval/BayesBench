"""Decision rules and plain-language explanations for BayesBench.

Recommendations use four inputs:
- posterior probability of superiority,
- the user's decision-confidence threshold,
- the practical-equivalence margin (ROPE),
- expected regret for each choice.

A variant is never selected only because its probability of being better is
above 50%. It must clear the confidence threshold, have lower expected regret,
and not be outweighed by a confident practical-equivalence result.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from bayes_engine import BayesianAnalysis

Action = Literal[
    "choose_a",
    "choose_b",
    "collect_more_data",
    "no_meaningful_difference",
]

ACTION_TITLES: dict[str, str] = {
    "choose_a": "Choose A",
    "choose_b": "Choose B",
    "collect_more_data": "Collect more data",
    "no_meaningful_difference": "No meaningful difference established",
}

_MODEL_ASSUMPTIONS: tuple[str, ...] = (
    (
        "Visitors are modeled as independent Bernoulli trials, with a constant "
        "conversion probability within each variant."
    ),
    (
        "The same Beta prior is applied to both variants. The prior can matter "
        "most when the sample size is small."
    ),
    (
        "Observed conversion rates are raw data summaries, while posterior means "
        "combine the data with the prior and drive the probability statements."
    ),
    (
        "The model assumes no interference between variants, no selection bias, "
        "and that each visitor's outcome is binary."
    ),
)


@dataclass(frozen=True)
class Recommendation:
    """A decision with a numeric justification, assumptions, and uncertainty notes."""

    action: Action
    title: str
    summary: str
    justification: tuple[str, ...]
    uncertainty_notes: tuple[str, ...]
    model_assumptions: tuple[str, ...] = ()
    what_could_change: tuple[str, ...] = ()


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _pp(value: float) -> str:
    """Format a proportion as percentage points, keeping tiny values visible."""

    points = value * 100.0
    if abs(points) < 5e-9:
        points = 0.0
    if points == 0.0:
        return "0.00 pp"
    if abs(points) < 0.0001:
        return f"{points:.2e} pp"
    if abs(points) < 0.01:
        return f"{points:.4f} pp"
    return f"{points:.2f} pp"


def _signed_points(value: float) -> str:
    points = value * 100.0
    if abs(points) < 5e-9:
        points = 0.0
    if points == 0.0:
        return "+0.00"
    if abs(points) < 0.0001:
        return f"{points:+.2e}"
    if abs(points) < 0.01:
        return f"{points:+.4f}"
    return f"{points:+.2f}"


def _signed_pp(value: float) -> str:
    return f"{_signed_points(value)} pp"


def _interval_pp(lower: float, upper: float) -> str:
    return f"[{_signed_points(lower)}, {_signed_points(upper)}] pp"


def _model_note() -> str:
    return (
        "This is probabilistic evidence under the Beta-Binomial model, not proof. "
        "It assumes independent observations, a constant conversion probability "
        "within each variant, and that the chosen prior is appropriate."
    )


def _threshold_note(analysis: BayesianAnalysis) -> str:
    threshold = analysis.inputs.confidence_threshold
    margin = analysis.inputs.rope_threshold
    return (
        f"The recommendation depends on your settings: a {_pct(threshold)} decision "
        f"confidence threshold and a ±{_pp(margin)} practical-equivalence margin. "
        "Changing either threshold can change the recommended action. The "
        "confidence threshold is a decision heuristic, not a frequentist error-rate "
        "promise or a probability that the chosen variant is truly better. The "
        "recommendation comes from your rule settings, not from an objective truth."
    )


def _what_could_change(analysis: BayesianAnalysis, action: Action) -> tuple[str, ...]:
    """Explain what new information or settings could alter the recommendation."""

    threshold = _pct(analysis.inputs.confidence_threshold)
    margin = _pp(analysis.inputs.rope_threshold)

    if action == "choose_b":
        first = (
            f"More data could lower Variant B's probability of superiority below "
            f"{threshold} or change expected regret enough that B no longer has the "
            "lower loss. That could move the action to Collect more data, or even "
            "reverse the choice if the evidence shifts toward A."
        )
    elif action == "choose_a":
        first = (
            f"More data could lower Variant A's probability of superiority below "
            f"{threshold} or change expected regret enough that A no longer has the "
            "lower loss. That could move the action to Collect more data, or even "
            "reverse the choice if the evidence shifts toward B."
        )
    elif action == "no_meaningful_difference":
        first = (
            f"More data could show that |pB − pA| is larger than ±{margin}, or a "
            "narrower practical-equivalence margin could make equivalence harder to "
            "establish. Either change could move the action to Collect more data."
        )
    else:
        first = (
            f"More data could lift one variant's probability of superiority to "
            f"{threshold}, or show that |pB − pA| is likely within ±{margin}. "
            "Either result would resolve the current uncertainty."
        )

    return (
        first,
        (
            "A different prior could shift the posterior, especially when the "
            "sample size is small. The prior sensitivity section compares reference "
            "priors when that section is enabled."
        ),
        (
            "Different decision settings can change the action even when the "
            "statistical evidence is unchanged. The decision robustness section "
            "shows how the recommendation moves across thresholds and margins when "
            "it is enabled."
        ),
    )

def _difference_interval_sentence(analysis: BayesianAnalysis) -> str:
    """Describe the 95% interval for pB - pA and its overlap with the ROPE."""

    lower = analysis.difference.credible_lower
    upper = analysis.difference.credible_upper
    margin = analysis.inputs.rope_threshold
    interval = _interval_pp(lower, upper)

    if lower > 0.0:
        text = (
            f"The 95% credible interval for pB − pA is {interval}, entirely above zero."
        )
    elif upper < 0.0:
        text = (
            f"The 95% credible interval for pB − pA is {interval}, entirely below zero."
        )
    else:
        text = (
            f"The 95% credible interval for pB − pA is {interval} and includes zero, "
            "so the interval alone does not rule out no difference."
        )

    if lower <= margin and upper >= -margin:
        text += (
            f" It overlaps the ±{_pp(margin)} practical-equivalence band, so a "
            "difference smaller than the margin remains plausible."
        )
    else:
        text += (
            f" It lies entirely outside the ±{_pp(margin)} practical-equivalence band."
        )
    return text


def _choose_variant(analysis: BayesianAnalysis, winner: str) -> Recommendation:
    """Build a recommendation when A or B qualifies as the chosen variant."""

    threshold = analysis.inputs.confidence_threshold
    margin = analysis.inputs.rope_threshold
    p_rope = analysis.probability_practical_equivalence

    if winner == "B":
        loser = "A"
        leader_probability = analysis.probability_b_better
        regret_leader = analysis.expected_regret_b
        regret_loser = analysis.expected_regret_a
        diff_mean = analysis.difference.mean
        diff_lower = analysis.difference.credible_lower
        diff_upper = analysis.difference.credible_upper
    else:
        loser = "B"
        leader_probability = analysis.probability_a_better
        regret_leader = analysis.expected_regret_a
        regret_loser = analysis.expected_regret_b
        # Orient the difference as pA - pB for the chosen winner.
        diff_mean = -analysis.difference.mean
        diff_lower = -analysis.difference.credible_upper
        diff_upper = -analysis.difference.credible_lower

    summary = (
        f"The posterior favors Variant {winner} with a {_pct(leader_probability)} "
        f"probability of being better than Variant {loser}, above your "
        f"{_pct(threshold)} decision threshold. Choosing {winner} also has the lower "
        f"expected regret ({_pp(regret_leader)} vs. {_pp(regret_loser)} for {loser}). "
        f"In plain terms, Variant {winner} is more likely to have the higher true "
        "conversion rate, and choosing it has the smaller average loss across draws, counting zero when that "
        "judgment is correct."
    )

    justification = (
        (
            f"Probability {winner} is better than {loser} is "
            f"{_pct(leader_probability)}, which meets your {_pct(threshold)} "
            "decision-confidence threshold. This is a probability of superiority, "
            "not a measure of how large the gain is."
        ),
        (
            f"Expected regret is {_pp(regret_loser)} if you choose {loser} and "
            f"{_pp(regret_leader)} if you choose {winner}. Choosing {winner} has the "
            "lower expected loss. Expected regret is the average drop in conversion "
            "rate across draws, including zero when the choice is best."
        ),
        (
            f"The posterior mean difference (p{winner} − p{loser}) is "
            f"{_signed_pp(diff_mean)}, with a 95% credible interval of "
            f"{_interval_pp(diff_lower, diff_upper)}."
        ),
        (
            f"The probability that |pB − pA| ≤ {_pp(margin)} is {_pct(p_rope)}, "
            f"below your {_pct(threshold)} confidence threshold, so practical "
            "equivalence is not established."
        ),
    )

    uncertainty_notes = (
        _difference_interval_sentence(analysis),
        _model_note(),
        _threshold_note(analysis),
    )

    action: Action = "choose_b" if winner == "B" else "choose_a"
    return Recommendation(
        action=action,
        title=ACTION_TITLES[action],
        summary=summary,
        justification=justification,
        uncertainty_notes=uncertainty_notes,
        model_assumptions=_MODEL_ASSUMPTIONS,
        what_could_change=_what_could_change(analysis, action),
    )


def _no_meaningful_difference(analysis: BayesianAnalysis) -> Recommendation:
    threshold = analysis.inputs.confidence_threshold
    margin = analysis.inputs.rope_threshold
    p_b = analysis.probability_b_better
    p_a = analysis.probability_a_better
    p_equal = analysis.probability_equal
    p_rope = analysis.probability_practical_equivalence
    leader = "B" if p_b >= p_a else "A"
    leader_probability = max(p_a, p_b)

    summary = (
        f"The variants are practically equivalent within ±{_pp(margin)} for this "
        f"decision: the posterior probability that |pB − pA| ≤ {_pp(margin)} is "
        f"{_pct(p_rope)}, at or above your {_pct(threshold)} confidence threshold. "
        "The rule therefore does not pick a winner. This is not a claim that the "
        "true conversion rates are identical."
    )

    if leader_probability >= threshold:
        superiority_text = (
            f"Probability {leader} is better than the other variant is "
            f"{_pct(leader_probability)}, which clears the {_pct(threshold)} "
            "superiority threshold, but the practical-equivalence result takes "
            f"precedence because the difference is likely within the ±{_pp(margin)} "
            "margin."
        )
    else:
        superiority_text = (
            f"Probability B is better than A is {_pct(p_b)}; probability A is better "
            f"than B is {_pct(p_a)}; exact ties account for {_pct(p_equal)}. Neither "
            f"superiority probability reaches your {_pct(threshold)} confidence "
            "threshold, so a winner is not established alongside practical equivalence."
        )

    justification = (
        (
            f"The probability that |pB − pA| ≤ {_pp(margin)} is {_pct(p_rope)}. This "
            f"meets your {_pct(threshold)} decision-confidence threshold for "
            "practical equivalence."
        ),
        superiority_text,
        (
            f"Expected regret is {_pp(analysis.expected_regret_a)} if you choose A "
            f"and {_pp(analysis.expected_regret_b)} if you choose B. Expected regret "
            "is the average loss in conversion rate, including zero when the chosen variant is "
            "the better one."
        ),
    )

    interval = _interval_pp(
        analysis.difference.credible_lower, analysis.difference.credible_upper
    )
    lower = analysis.difference.credible_lower
    upper = analysis.difference.credible_upper
    if lower >= -margin and upper <= margin:
        interval_note = (
            f"The 95% credible interval for pB − pA is {interval}, entirely inside "
            f"the ±{_pp(margin)} practical-equivalence band."
        )
    elif upper < -margin:
        interval_note = (
            f"The 95% credible interval for pB − pA is {interval}, entirely below "
            f"the ±{_pp(margin)} practical-equivalence band. A meaningful difference "
            "in favor of A remains plausible in the interval."
        )
    elif lower > margin:
        interval_note = (
            f"The 95% credible interval for pB − pA is {interval}, entirely above "
            f"the ±{_pp(margin)} practical-equivalence band. A meaningful difference "
            "in favor of B remains plausible in the interval."
        )
    else:
        interval_note = (
            f"The 95% credible interval for pB − pA is {interval} and extends beyond "
            f"the ±{_pp(margin)} practical-equivalence band, so a meaningful "
            "difference cannot be ruled out in the tails."
        )

    uncertainty_notes = (
        (
            "'No meaningful difference established' does not mean the variants are "
            "identical. A real difference may exist, but the posterior indicates it "
            f"is likely within the ±{_pp(margin)} margin."
        ),
        interval_note,
        _model_note(),
        _threshold_note(analysis),
    )

    return Recommendation(
        action="no_meaningful_difference",
        title=ACTION_TITLES["no_meaningful_difference"],
        summary=summary,
        justification=justification,
        uncertainty_notes=uncertainty_notes,
        model_assumptions=_MODEL_ASSUMPTIONS,
        what_could_change=_what_could_change(analysis, "no_meaningful_difference"),
    )


def _collect_more_data(analysis: BayesianAnalysis) -> Recommendation:
    threshold = analysis.inputs.confidence_threshold
    margin = analysis.inputs.rope_threshold
    p_b = analysis.probability_b_better
    p_a = analysis.probability_a_better
    p_equal = analysis.probability_equal
    p_rope = analysis.probability_practical_equivalence
    regret_a = analysis.expected_regret_a
    regret_b = analysis.expected_regret_b

    summary = (
        f"Current evidence is not strong enough to choose a variant with "
        f"{_pct(threshold)} confidence, and it is not strong enough to conclude "
        f"practical equivalence within ±{_pp(margin)}. More data would help resolve "
        "the decision."
    )

    base_probabilities = (
        f"Probability B is better than A is {_pct(p_b)}; probability A is better "
        f"than B is {_pct(p_a)}; exact ties account for {_pct(p_equal)}."
    )
    if p_b >= threshold and regret_a <= regret_b:
        superiority_text = (
            f"{base_probabilities} B meets the {_pct(threshold)} superiority "
            "threshold, but choosing B would not have lower expected regret than "
            "choosing A, so the rule does not select B."
        )
    elif p_a >= threshold and regret_b <= regret_a:
        superiority_text = (
            f"{base_probabilities} A meets the {_pct(threshold)} superiority "
            "threshold, but choosing A would not have lower expected regret than "
            "choosing B, so the rule does not select A."
        )
    else:
        superiority_text = (
            f"{base_probabilities} Neither superiority probability reaches your "
            f"{_pct(threshold)} decision-confidence threshold."
        )

    if regret_a < regret_b:
        regret_text = (
            f"Expected regret is {_pp(regret_a)} if you choose A and {_pp(regret_b)} "
            "if you choose B, so A currently has the lower expected loss. Expected "
            "regret measures the average cost of a wrong choice, but it does not "
            "replace the confidence requirement."
        )
    elif regret_b < regret_a:
        regret_text = (
            f"Expected regret is {_pp(regret_a)} if you choose A and {_pp(regret_b)} "
            "if you choose B, so B currently has the lower expected loss. Expected "
            "regret measures the average cost of a wrong choice, but it does not "
            "replace the confidence requirement."
        )
    else:
        regret_text = (
            f"Expected regret is {_pp(regret_a)} whether you choose A or B. Expected "
            "regret measures the average cost of a wrong choice, but it does not "
            "replace the confidence requirement."
        )

    justification = (
        superiority_text,
        (
            f"The probability that |pB − pA| ≤ {_pp(margin)} is {_pct(p_rope)}, "
            f"below your {_pct(threshold)} confidence threshold, so practical "
            "equivalence is not established."
        ),
        regret_text,
        (
            "More observations can either push one variant's probability of "
            f"superiority to {_pct(threshold)} or show that the difference is likely "
            f"within ±{_pp(margin)}."
        ),
    )

    uncertainty_notes = (
        (
            "A lack of a confident decision is not evidence that A and B are equal. "
            "The posterior still allows meaningful differences in either direction."
        ),
        _difference_interval_sentence(analysis),
        _model_note(),
        _threshold_note(analysis),
    )

    return Recommendation(
        action="collect_more_data",
        title=ACTION_TITLES["collect_more_data"],
        summary=summary,
        justification=justification,
        uncertainty_notes=uncertainty_notes,
        model_assumptions=_MODEL_ASSUMPTIONS,
        what_could_change=_what_could_change(analysis, "collect_more_data"),
    )


def decide_action(
    *,
    probability_b_better: float,
    probability_a_better: float,
    probability_practical_equivalence: float,
    expected_regret_a: float,
    expected_regret_b: float,
    confidence_threshold: float,
) -> Action:
    """Apply the four-outcome decision rule to already-computed evidence.

    This pure function is shared by ``recommend`` and the decision robustness
    analysis so both use exactly the same rule.

    Rule order:
    1. If P(|pB - pA| <= margin) >= confidence threshold, conclude practical
       equivalence and do not pick a winner.
    2. Otherwise choose B if P(B > A) >= confidence threshold and B has strictly
       lower expected regret.
    3. Otherwise choose A if P(A > B) >= confidence threshold and A has strictly
       lower expected regret.
    4. Otherwise ask for more data.
    """

    values = (
        probability_b_better,
        probability_a_better,
        probability_practical_equivalence,
        expected_regret_a,
        expected_regret_b,
        confidence_threshold,
    )
    if not all(isfinite(float(value)) for value in values):
        raise ValueError("Decision inputs must be finite numbers.")
    if not (0.0 < float(confidence_threshold) < 1.0):
        raise ValueError("confidence_threshold must be between 0 and 1.")
    for name, probability in (
        ("probability_b_better", probability_b_better),
        ("probability_a_better", probability_a_better),
        ("probability_practical_equivalence", probability_practical_equivalence),
    ):
        if not (0.0 <= float(probability) <= 1.0):
            raise ValueError(f"{name} must be between 0 and 1.")
    if float(expected_regret_a) < 0.0 or float(expected_regret_b) < 0.0:
        raise ValueError("Expected regret must be non-negative.")

    if float(probability_practical_equivalence) >= float(confidence_threshold):
        return "no_meaningful_difference"

    if (
        float(probability_b_better) >= float(confidence_threshold)
        and float(expected_regret_a) > float(expected_regret_b)
    ):
        return "choose_b"

    if (
        float(probability_a_better) >= float(confidence_threshold)
        and float(expected_regret_b) > float(expected_regret_a)
    ):
        return "choose_a"

    return "collect_more_data"


def recommend(analysis: BayesianAnalysis) -> Recommendation:
    """Return a recommendation and its reasoning for a completed analysis.

    The action comes from ``decide_action``; this function selects the matching
    explanation. Rule order: practical equivalence, Choose B, Choose A, then
    Collect more data.
    """

    action = decide_action(
        probability_b_better=analysis.probability_b_better,
        probability_a_better=analysis.probability_a_better,
        probability_practical_equivalence=analysis.probability_practical_equivalence,
        expected_regret_a=analysis.expected_regret_a,
        expected_regret_b=analysis.expected_regret_b,
        confidence_threshold=analysis.inputs.confidence_threshold,
    )

    if action == "no_meaningful_difference":
        return _no_meaningful_difference(analysis)
    if action == "choose_b":
        return _choose_variant(analysis, "B")
    if action == "choose_a":
        return _choose_variant(analysis, "A")
    return _collect_more_data(analysis)
