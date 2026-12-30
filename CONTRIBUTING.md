# Contributing to BayesBench

Use a fresh virtual environment and install requirements-dev.txt as described in
the [README](README.md). Run `python -m pytest -q` from the repository root.

For statistical changes, state the estimand, assumptions, units and method.
Add an independent reference or analytical identity. For randomized tests fix
the seed before evaluating the result and justify tolerances from sampling
variation. Include zero and all-success cases, asymmetric priors and one
concentrated case where relevant. Update [METHODS.md](METHODS.md).

For dashboard changes, exercise Streamlit AppTest and check the running app
in light and dark mode, including a narrow screen. Use synthetic counts in
screenshots and examples. Review downloadable reports for field consistency
and strict JSON. Add report fields compatibly or document a schema change.

Include the test command, Python version, known limitations and any measured
runtime or allocation impact in the pull request. Keep virtual environments,
credentials and personal or customer data out of changes.
