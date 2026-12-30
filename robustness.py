"""Decision robustness analysis for BayesBench.

Evaluates how the recommendation changes across a grid of confidence
thresholds and practical-equivalence margins. The posterior samples and
statistical evidence are fixed for one analysis; only the user-chosen decision
settings change. This makes the separation between statistical evidence and
decision preferences explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Sequence

import numpy as np

from bayes_engine import BayesianAnalysis
from decision_engine import ACTION_TITLES, Action, decide_action

DEFAULT_CONFIDENCE_THRESHOLDS: tuple[float, ...] = (
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)
DEFAULT_ROPE_MARGINS_PP: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0)
ROBUSTNESS_NOTE = (
    "Statistical evidence (posterior probabilities and expected regret) is fixed "
    "for this analysis. Only the confidence threshold and practical-equivalence "
    "margin change across the grid. The grid includes a fixed set of reasonable "
    "values plus your current settings; it does not cover every possible choice. "
    "Decision settings are preferences, not objective truths."
)


@dataclass(frozen=True)
class RobustnessCell:
    """One threshold/margin combination in the robustness grid."""

    confidence_threshold: float
    margin: float
    probability_practical_equivalence: float
    action: Action
    title: str
    is_current: bool


@dataclass(frozen=True)
class RobustnessRow:
    """All margin cells for one confidence threshold."""

    confidence_threshold: float
    cells: tuple[RobustnessCell, ...]

    def cell_for_margin(self, margin: float) -> RobustnessCell:
        for cell in self.cells:
            if isclose(cell.margin, margin, rel_tol=0.0, abs_tol=1e-12):
                return cell
        raise KeyError(f"No robustness cell for margin {margin}.")


@dataclass(frozen=True)
class DecisionRobustnessResult:
    """Recommendation stability across confidence thresholds and margins."""

    thresholds: tuple[float, ...]
    margins: tuple[float, ...]
    rows: tuple[RobustnessRow, ...]
    current_action: Action
    current_title: str
    current_confidence_threshold: float
    current_margin: float
    tested_settings: int
    agreement_count: int
    agreement_share: float
    is_stable: bool
    explanation: str
    note: str

    def cell_for(self, confidence: float, margin: float) -> RobustnessCell:
        for row in self.rows:
            if isclose(row.confidence_threshold, confidence, rel_tol=0.0, abs_tol=1e-12):
                return row.cell_for_margin(margin)
        raise KeyError(f"No robustness row for confidence {confidence}.")


def _merge_sorted_unique(
    defaults: Sequence[float],
    current: float,
    *,
    label: str,
    minimum: float,
    maximum: float,
    include_maximum: bool,
) -> tuple[float, ...]:
    """Merge defaults with the current setting and validate all values."""

    merged: list[float] = []
    for value in (*defaults, current):
        if isinstance(value, bool):
            raise ValueError(f"{label} values must be numbers.")
        numeric = float(value)
        if not isfinite(numeric):
            raise ValueError(f"{label} values must be finite.")
        if numeric < minimum or numeric > maximum or (
            not include_maximum and numeric == maximum
        ):
            if include_maximum:
                raise ValueError(
                    f"{label} values must be between {minimum} and {maximum}."
                )
            raise ValueError(
                f"{label} values must be at least {minimum} and less than {maximum}."
            )
        if not any(isclose(numeric, existing, rel_tol=0.0, abs_tol=1e-12) for existing in merged):
            merged.append(numeric)
    return tuple(sorted(merged))


def evaluate_decision_robustness(
    analysis: BayesianAnalysis,
    *,
    confidence_thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    margin_thresholds: Sequence[float] | None = None,
    margin_thresholds_pp: Sequence[float] | None = None,
) -> DecisionRobustnessResult:
    """Evaluate the shared decision rule over a threshold and margin grid.

    ``confidence_thresholds`` are proportions in (0, 1). Margins can be passed
    as ``margin_thresholds`` in absolute proportion units (0.01 = 1 pp) or as
    ``margin_thresholds_pp`` in percentage points. Do not pass both. The
    current analysis settings are always included in the grid.
    """

    if margin_thresholds is not None and margin_thresholds_pp is not None:
        raise ValueError("Pass either margin_thresholds or margin_thresholds_pp, not both.")
    if margin_thresholds is None:
        if margin_thresholds_pp is None:
            margin_thresholds_pp = DEFAULT_ROPE_MARGINS_PP
        margin_thresholds = tuple(float(value) / 100.0 for value in margin_thresholds_pp)

    thresholds = _merge_sorted_unique(
        confidence_thresholds,
        analysis.inputs.confidence_threshold,
        label="Confidence thresholds",
        minimum=0.0,
        maximum=1.0,
        include_maximum=False,
    )
    margins = _merge_sorted_unique(
        margin_thresholds,
        analysis.inputs.rope_threshold,
        label="Practical-equivalence margins",
        minimum=0.0,
        maximum=1.0,
        include_maximum=False,
    )

    diff = np.asarray(analysis.difference_samples, dtype=np.float64)
    if diff.ndim != 1 or diff.size == 0:
        raise ValueError("Analysis contains no difference samples for robustness analysis.")
    if not np.all(np.isfinite(diff)):
        raise ValueError("Analysis difference samples must be finite.")

    current_confidence = float(analysis.inputs.confidence_threshold)
    current_margin = float(analysis.inputs.rope_threshold)
    current_action = decide_action(
        probability_b_better=analysis.probability_b_better,
        probability_a_better=analysis.probability_a_better,
        probability_practical_equivalence=analysis.probability_practical_equivalence,
        expected_regret_a=analysis.expected_regret_a,
        expected_regret_b=analysis.expected_regret_b,
        confidence_threshold=current_confidence,
    )

    probability_rope_by_margin: dict[float, float] = {}
    absolute = np.abs(diff)
    for margin in margins:
        if isclose(margin, current_margin, rel_tol=0.0, abs_tol=1e-12):
            probability_rope_by_margin[margin] = float(
                analysis.probability_practical_equivalence
            )
        else:
            probability_rope_by_margin[margin] = float(np.mean(absolute <= margin))

    rows: list[RobustnessRow] = []
    agreement_count = 0
    tested_settings = 0
    for confidence in thresholds:
        cells: list[RobustnessCell] = []
        for margin in margins:
            is_current = isclose(
                confidence, current_confidence, rel_tol=0.0, abs_tol=1e-12
            ) and isclose(margin, current_margin, rel_tol=0.0, abs_tol=1e-12)
            probability_rope = probability_rope_by_margin[margin]
            action = decide_action(
                probability_b_better=analysis.probability_b_better,
                probability_a_better=analysis.probability_a_better,
                probability_practical_equivalence=probability_rope,
                expected_regret_a=analysis.expected_regret_a,
                expected_regret_b=analysis.expected_regret_b,
                confidence_threshold=confidence,
            )
            cells.append(
                RobustnessCell(
                    confidence_threshold=confidence,
                    margin=margin,
                    probability_practical_equivalence=probability_rope,
                    action=action,
                    title=ACTION_TITLES[action],
                    is_current=is_current,
                )
            )
            tested_settings += 1
            if action == current_action:
                agreement_count += 1
        rows.append(
            RobustnessRow(
                confidence_threshold=confidence,
                cells=tuple(cells),
            )
        )

    agreement_share = agreement_count / tested_settings if tested_settings else 0.0
    is_stable = tested_settings > 0 and agreement_count == tested_settings
    if is_stable:
        explanation = (
            f"Within the tested grid, the current recommendation "
            f"({ACTION_TITLES[current_action]}) is unchanged across all "
            f"{tested_settings} threshold–margin combinations."
        )
    else:
        explanation = (
            f"Within the tested grid, the current recommendation "
            f"({ACTION_TITLES[current_action]}) appears in {agreement_count} of "
            f"{tested_settings} settings ({agreement_share * 100:.1f}%). Other "
            "settings return different actions because the rule thresholds changed, "
            "not because the statistical evidence changed."
        )

    return DecisionRobustnessResult(
        thresholds=thresholds,
        margins=margins,
        rows=tuple(rows),
        current_action=current_action,
        current_title=ACTION_TITLES[current_action],
        current_confidence_threshold=current_confidence,
        current_margin=current_margin,
        tested_settings=tested_settings,
        agreement_count=agreement_count,
        agreement_share=agreement_share,
        is_stable=is_stable,
        explanation=explanation,
        note=ROBUSTNESS_NOTE,
    )
