"""Smoke and interaction tests for the Streamlit dashboard using AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=30)


def _recommendation_markdown(app: AppTest) -> str:
    return "\n".join(
        markdown.value
        for markdown in app.markdown
        if 'class="bb-rec ' in markdown.value
    )


def _error_markdown(app: AppTest) -> str:
    return "\n".join(
        markdown.value for markdown in app.markdown if 'role="alert"' in markdown.value
    )


def test_default_dashboard_renders_results_charts_and_download() -> None:
    app = _app().run()

    assert not app.exception
    assert len(app.number_input) == 10
    values = [widget.value for widget in app.number_input]
    assert values == [1250, 140, 1230, 185, 1.0, 1.0, 0.95, 1.0, 200000, 42]

    recommendation = _recommendation_markdown(app)
    assert "Choose B" in recommendation
    assert "Probability of superiority" in recommendation
    assert "Expected regret" in recommendation
    assert "Statistical justification" in recommendation
    assert "Uncertainty considerations" in recommendation
    assert "Model assumptions" in recommendation
    assert "What could change this conclusion" in recommendation
    assert "99.79%" in recommendation

    assert len(app.get("plotly_chart")) == 5
    assert len(app.get("download_button")) == 2
    assert len(app.button) == 2
    assert app.button[0].label == "Load example"
    assert app.button[1].label == "Reset"
    assert len(app.checkbox) == 2
    assert all(widget.value for widget in app.checkbox)
    assert not _error_markdown(app)

    all_markdown = "\n".join(markdown.value for markdown in app.markdown)
    assert "Posterior distribution comparison" in all_markdown
    assert "Posterior difference distribution" in all_markdown
    assert "Credible interval comparison" in all_markdown
    assert "Monte Carlo diagnostics" in all_markdown
    assert "Independent numerical check" in all_markdown
    assert "Prior sensitivity analysis" in all_markdown
    assert "Robust across tested priors" in all_markdown
    assert "Decision robustness analysis" in all_markdown
    assert "Your current setting" in all_markdown
    assert "Model summary" in all_markdown
    assert "How to read this:" in all_markdown


def test_changing_inputs_updates_recommendation_and_load_example_resets_state() -> None:
    app = _app().run()

    # Raising Variant A conversions from 140 to 230 flips the decision to A.
    app.number_input[1].set_value(230).run()
    assert not app.exception
    assert "Choose A" in _recommendation_markdown(app)

    # Load example restores every input and the original B recommendation.
    app.button[0].click().run()
    assert not app.exception
    values = [widget.value for widget in app.number_input]
    assert values == [1250, 140, 1230, 185, 1.0, 1.0, 0.95, 1.0, 200000, 42]
    assert "Choose B" in _recommendation_markdown(app)
    assert len(app.get("plotly_chart")) == 5


def test_reset_button_restores_defaults() -> None:
    app = _app().run()
    app.number_input[1].set_value(230).run()
    assert "Choose A" in _recommendation_markdown(app)

    app.button[1].click().run()
    assert not app.exception
    values = [widget.value for widget in app.number_input]
    assert values == [1250, 140, 1230, 185, 1.0, 1.0, 0.95, 1.0, 200000, 42]
    assert "Choose B" in _recommendation_markdown(app)


def test_optional_analysis_sections_can_be_disabled() -> None:
    app = _app().run()
    app.checkbox[0].uncheck().run()
    app.checkbox[1].uncheck().run()
    assert not app.exception

    all_markdown = "\n".join(markdown.value for markdown in app.markdown)
    assert "Prior sensitivity analysis" not in all_markdown
    assert "Decision robustness analysis" not in all_markdown
    assert len(app.get("plotly_chart")) == 3
    assert len(app.get("download_button")) == 2


def test_invalid_inputs_show_clear_errors_and_no_results() -> None:
    app = _app().run()

    app.number_input[0].set_value(0).run()  # zero visitors for Variant A
    assert not app.exception
    errors = _error_markdown(app)
    assert "Check your experiment inputs" in errors
    assert "Variant A visitors must be between 1 and 1,000,000,000" in errors
    assert _recommendation_markdown(app) == ""
    assert len(app.get("plotly_chart")) == 0
    assert len(app.get("download_button")) == 0

    # Recover, then try conversions greater than visitors.
    app.button[0].click().run()
    app.number_input[3].set_value(2000).run()
    errors = _error_markdown(app)
    assert "Variant B conversions (2,000) cannot be greater than visitors (1,230)." in errors
    assert _recommendation_markdown(app) == ""


@pytest.mark.parametrize(
    ("input_index", "invalid_value", "expected_error"),
    [
        (4, 0.0, "Prior alpha must be between 0.05 and 1,000,000."),
        (5, -2.0, "Prior beta must be between 0.05 and 1,000,000."),
        (6, 1.0, "Decision confidence threshold must be greater than 0.50 and less than 1.00."),
        (8, 3_000_000, "Monte Carlo sample count must be a whole number between 100,000 and 2,000,000."),
        (9, -1, "Random seed must be a whole number between 0 and 4,294,967,295."),
    ],
)
def test_advanced_setting_validation_is_wired_to_the_dashboard(
    input_index: int, invalid_value: float, expected_error: str
) -> None:
    app = _app().run()
    app.number_input[input_index].set_value(invalid_value).run()
    assert not app.exception
    errors = _error_markdown(app)
    assert expected_error in errors
    assert _recommendation_markdown(app) == ""


def test_custom_prior_and_analysis_settings_flow_into_results() -> None:
    app = _app().run()
    app.number_input[4].set_value(2.0).run()  # prior alpha
    app.number_input[5].set_value(5.0).run()  # prior beta
    app.number_input[8].set_value(100_000).run()  # Monte Carlo samples
    app.number_input[9].set_value(7).run()  # seed
    assert not app.exception

    all_markdown = "\n".join(markdown.value for markdown in app.markdown)
    assert "Prior Beta(2, 5)" in all_markdown
    assert "Beta(142, 1,115)" in all_markdown  # A: 2 + 140, 5 + (1250 - 140)
    assert "Beta(187, 1,050)" in all_markdown  # B: 2 + 185, 5 + (1230 - 185)
    assert "Monte Carlo · 100,000 draws" in all_markdown
    assert "random seed 7" in all_markdown
    assert "Choose B" in _recommendation_markdown(app)


def test_small_experiment_shows_collect_more_data_recommendation() -> None:
    app = _app().run()
    for index, value in ((0, 200), (1, 20), (2, 200), (3, 24)):
        app.number_input[index].set_value(value).run()
    assert not app.exception
    recommendation = _recommendation_markdown(app)
    assert "Collect more data" in recommendation
    assert "More evidence needed" in recommendation
    assert "Statistical justification" in recommendation
