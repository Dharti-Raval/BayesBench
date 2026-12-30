"""Exercise the actual Streamlit entry point, page transitions and controls."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def open_app():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def navigate(app, page):
    app.selectbox(key="workspace").select(page).run()
    assert not app.exception and not app.error
    return app


def test_pages_and_state():
    app = open_app()
    app.number_input(key="bb_conversions_a").set_value(171).run()
    for title, charts, reports in [
        ("Decision analysis",0,1), ("Prediction & priors",3,1),
        ("Experiment planning",1,1), ("Sequential evidence",1,1),
        ("Reports",0,3), ("A/B overview",5,2)
    ]:
        navigate(app,title)
        assert len(app.get("plotly_chart")) == charts
        assert len(app.get("download_button")) == reports
    assert app.number_input(key="bb_conversions_a").value == 171


def test_manage_variants():
    app = navigate(open_app(),"Variant comparison")
    assert len(app.text_input) == 3
    assert len(app.get("plotly_chart")) == 3
    assert len(app.get("download_button")) == 3
    next(b for b in app.button if b.label == "Add variant").click().run()
    assert len(app.text_input) == 4
    app.text_input[3].set_value("A").run()
    assert app.error and not app.get("download_button")
    app.text_input[3].set_value("Checkout").run()
    app.button(key="remove1").click().run()
    assert [x.value for x in app.text_input] == ["A","C","Checkout"]
    app.checkbox(key="lab_separate").check().run()
    app.number_input(key="lab_a3").set_value(3.).run()
    assert not app.exception and not app.error
    next(b for b in app.button if "Reset research" in b.label).click().run()
    assert [x.value for x in app.text_input] == ["A","B","C"]


def test_batches_and_validation():
    app = navigate(open_app(),"Sequential evidence")
    app.text_area[0].set_value("100,30,100,20\n100,12,100,25").run()
    assert len(app.dataframe[0].value) == 3
    app.text_area[0].set_value("1,2,3,4").run()
    assert app.error and not app.exception


def test_prior_switch():
    app = open_app()
    app.selectbox(key="lab_ab_prior").select("Jeffreys").run()
    assert app.number_input(key="bb_prior_alpha").value == .5
    app.selectbox(key="lab_ab_prior").select("Mean and effective count").run()
    assert app.number_input(key="bb_prior_beta").value == 9.
    app.button(key="bb_reset_inputs").click().run()
    assert app.number_input(key="bb_prior_beta").value == 1
