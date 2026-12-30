"""Prior sensitivity analysis for BayesBench.

Compares the user-selected prior with three reference priors using the same
experiment data, decision settings, sample count, and random seed:

1. Uniform prior: Beta(1, 1)
2. Jeffreys prior: Beta(0.5, 0.5)
3. Symmetric weakly informative prior: Beta(2, 2)
4. The user-selected prior: Beta(alpha, beta)

Every scenario is a full Bayesian analysis. The main dashboard analysis is
never changed by this module; it always keeps the user's selected prior.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal, Sequence

from bayes_engine import AnalysisInputs, BayesianAnalysis, run_analysis
from decision_engine import ACTION_TITLES, Action, Recommendation, recommend

SensitivityClass = Literal["robust", "somewhat_sensitive", "highly_sensitive"]

SENSITIVITY_LABELS: dict[SensitivityClass, str] = {
    "robust": "Robust across tested priors",
    "somewhat_sensitive": "Somewhat sensitive to prior assumptions",
    "highly_sensitive": "Highly sensitive to prior assumptions",
}

SENSITIVITY_CRITERIA = (
    "Criteria use distinct tested priors (an identical prior is counted once). "
    "Robust: every tested prior returns the same action as the main analysis. "
    "Somewhat sensitive: the action changes, but every tested prior puts P(B > A) "
    "strictly on the same side of 50%, so the leading variant does not change. "
    "Highly sensitive: the leading variant changes, or at least one prior lands "
    "exactly at 50% while another differs. These labels describe only the tested "
    "priors and do not establish universal prior robustness."
)

_ACTION_ORDER: tuple[Action, ...] = (
    "choose_a",
    "choose_b",
    "collect_more_data",
    "no_meaningful_difference",
)


def format_prior_parameter(value: float) -> str:
    """Format a Beta shape parameter for labels."""

    numeric = float(value)
    if abs(numeric - round(numeric)) < 1e-9:
        return f"{int(round(numeric)):,}"
    return f"{numeric:.4g}"


def prior_display_name(spec: "PriorSpec") -> str:
    """Return a readable label that includes the Beta parameters."""

    return (
        f"{spec.label} · Beta({format_prior_parameter(spec.alpha)}, "
        f"{format_prior_parameter(spec.beta)})"
    )


@dataclass(frozen=True)
class PriorSpec:
    """Definition of one prior scenario."""

    key: str
    label: str
    alpha: float
    beta: float
    is_user_prior: bool = False


@dataclass(frozen=True)
class PriorScenario:
    """Completed analysis and recommendation for one prior."""

    spec: PriorSpec
    analysis: BayesianAnalysis
    recommendation: Recommendation

    @property
    def name(self) -> str:
        return prior_display_name(self.spec)


@dataclass(frozen=True)
class PriorSensitivityResult:
    """Comparison of the user's prior with reference priors."""

    scenarios: tuple[PriorScenario, ...]
    classification: SensitivityClass
    classification_label: str
    explanation: str
    criteria: str
    main_action: Action
    unique_prior_count: int
    agreement_count: int
    direction_stable: bool
    probability_b_better_min: float
    probability_b_better_max: float
    probability_a_better_min: float
    probability_a_better_max: float
    duplicate_priors_present: bool

    @property
    def user_scenario(self) -> PriorScenario:
        for scenario in self.scenarios:
            if scenario.spec.is_user_prior:
                return scenario
        raise ValueError("Prior sensitivity result has no user-prior scenario.")


def build_prior_specs(user_alpha: float, user_beta: float) -> tuple[PriorSpec, ...]:
    """Build the three reference priors plus the user-selected prior."""

    return (
        PriorSpec("uniform", "Uniform prior", 1.0, 1.0, False),
        PriorSpec("jeffreys", "Jeffreys prior", 0.5, 0.5, False),
        PriorSpec(
            "weakly_informative",
            "Symmetric weakly informative prior",
            2.0,
            2.0,
            False,
        ),
        PriorSpec(
            "user",
            "Your selected prior",
            float(user_alpha),
            float(user_beta),
            True,
        ),
    )


def classify_sensitivity(
    main_action: Action,
    scenario_actions: Sequence[Action],
    probabilities_b_better: Sequence[float],
) -> tuple[SensitivityClass, str, str, bool]:
    """Classify prior sensitivity from distinct-prior scenario outcomes.

    Returns ``(classification, label, explanation, direction_stable)``.
    """

    actions = tuple(scenario_actions)
    probabilities = tuple(float(value) for value in probabilities_b_better)
    if not actions or len(actions) != len(probabilities):
        raise ValueError("Provide one action and one P(B > A) value per scenario.")
    if any(action not in ACTION_TITLES for action in actions):
        raise ValueError("Unknown decision action in sensitivity scenarios.")
    if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError("Probabilities P(B > A) must be within [0, 1].")

    distinct_count = len(actions)
    distinct_actions = sorted(
        set(actions), key=lambda action: _ACTION_ORDER.index(action)
    )
    action_titles = ", ".join(ACTION_TITLES[action] for action in distinct_actions)
    agreement_count = sum(action == main_action for action in actions)
    probability_min = min(probabilities)
    probability_max = max(probabilities)

    all_above_half = all(value > 0.5 for value in probabilities)
    all_below_half = all(value < 0.5 for value in probabilities)
    direction_stable = all_above_half or all_below_half
    leading = "B" if all_above_half else "A" if all_below_half else None

    if set(actions) == {main_action}:
        classification: SensitivityClass = "robust"
        explanation = (
            f"All {distinct_count} distinct tested priors return "
            f"{ACTION_TITLES[main_action]}. This shows stability across these "
            "tested priors only; it does not establish universal prior robustness."
        )
    elif direction_stable and leading is not None:
        classification = "somewhat_sensitive"
        side = "above" if leading == "B" else "below"
        explanation = (
            f"Across {distinct_count} distinct tested priors, P(B > A) stays "
            f"{side} 50% ({probability_min * 100:.2f}% to "
            f"{probability_max * 100:.2f}%), so Variant {leading} leads under every "
            f"tested prior. The recommended action still changes: {action_titles}. "
            f"{agreement_count} of {distinct_count} distinct priors match the main "
            f"action ({ACTION_TITLES[main_action]}). The conclusion depends on the "
            "prior as well as the decision settings."
        )
    else:
        classification = "highly_sensitive"
        crosses = any(value > 0.5 for value in probabilities) and any(
            value < 0.5 for value in probabilities
        )
        if crosses:
            movement = (
                f"P(B > A) ranges from {probability_min * 100:.2f}% to "
                f"{probability_max * 100:.2f}% and falls on both sides of 50%, "
                "so the leading variant changes with the prior."
            )
        else:
            movement = (
                f"P(B > A) ranges from {probability_min * 100:.2f}% to "
                f"{probability_max * 100:.2f}%, so the leading variant is not "
                "consistently on the same side of 50% (an exact 50% result is a tie)."
            )
        explanation = (
            f"Across {distinct_count} distinct tested priors, {movement} The "
            f"recommended actions are: {action_titles}. {agreement_count} of "
            f"{distinct_count} distinct priors match the main action "
            f"({ACTION_TITLES[main_action]}). Treat the conclusion as sensitive to "
            "the prior assumption; more data or a justified prior may be needed."
        )

    return classification, SENSITIVITY_LABELS[classification], explanation, direction_stable


def analyze_prior_sensitivity(
    base_inputs: AnalysisInputs,
    *,
    include_numerical_check: bool = False,
) -> PriorSensitivityResult:
    """Run full analyses for all reference priors and the user-selected prior.

    Every scenario uses the same counts, decision thresholds, Monte Carlo sample
    count, and random seed. Finite simulation error remains even with a shared seed. Deterministic seeding keeps
    the whole comparison reproducible.
    """

    if not isinstance(base_inputs, AnalysisInputs):
        raise TypeError("base_inputs must be an AnalysisInputs instance.")

    specs = build_prior_specs(base_inputs.prior_alpha, base_inputs.prior_beta)
    scenarios: list[PriorScenario] = []
    computed = {}
    for spec in specs:
        scenario_inputs = replace(
            base_inputs,
            prior_alpha=float(spec.alpha),
            prior_beta=float(spec.beta),
        )
        if scenario_inputs not in computed:
            computed[scenario_inputs] = run_analysis(
                scenario_inputs, include_numerical_check=include_numerical_check
            )
        analysis = computed[scenario_inputs]
        scenarios.append(
            PriorScenario(
                spec=spec,
                analysis=analysis,
                recommendation=recommend(analysis),
            )
        )

    scenario_tuple = tuple(scenarios)
    main_action = scenario_tuple[-1].recommendation.action

    # Count and classify distinct priors only, so a user prior equal to a
    # reference prior does not receive extra weight.
    seen: set[tuple[float, float]] = set()
    unique_scenarios: list[PriorScenario] = []
    for scenario in scenario_tuple:
        key = (round(scenario.spec.alpha, 12), round(scenario.spec.beta, 12))
        if key not in seen:
            seen.add(key)
            unique_scenarios.append(scenario)

    classification, label, explanation, direction_stable = classify_sensitivity(
        main_action,
        [scenario.recommendation.action for scenario in unique_scenarios],
        [scenario.analysis.probability_b_better for scenario in unique_scenarios],
    )

    probabilities_b = [scenario.analysis.probability_b_better for scenario in scenario_tuple]
    probabilities_a = [scenario.analysis.probability_a_better for scenario in scenario_tuple]
    agreement_count = sum(
        scenario.recommendation.action == main_action
        for scenario in unique_scenarios
    )

    return PriorSensitivityResult(
        scenarios=scenario_tuple,
        classification=classification,
        classification_label=label,
        explanation=explanation,
        criteria=SENSITIVITY_CRITERIA,
        main_action=main_action,
        unique_prior_count=len(unique_scenarios),
        agreement_count=agreement_count,
        direction_stable=direction_stable,
        probability_b_better_min=min(probabilities_b),
        probability_b_better_max=max(probabilities_b),
        probability_a_better_min=min(probabilities_a),
        probability_a_better_max=max(probabilities_a),
        duplicate_priors_present=len(unique_scenarios) < len(scenario_tuple),
    )
