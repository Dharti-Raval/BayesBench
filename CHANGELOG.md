# Changelog

## [3.0.0](https://github.com/Dharti-Raval/BayesBench/releases/tag/v3.0.0)

- Added joint simulation for up to ten independently modeled arms, pairwise
  comparisons, rank probabilities, regret and CSV summaries.
- Added decision analysis with meaningful effects, linear net value, EVPI and
  predictive EVSI for balanced follow-up samples.
- Added predictive distributions, prior checks, fixed-scenario planning and
  cumulative evidence replay.
- Added prior presets, effective count controls, numerical warnings and exact
  binomial intervals for selected Monte Carlo proportions.
- Improved upper-bound precision, integration breakpoints, chart sampling,
  per-session reuse and duplicate prior handling. High-rate A/B seed sequences
  may produce different draws because failure probabilities are simulated.
- Retained the A/B schema 2.0 with additive diagnostics. New research JSON
  supplements use 3.0. Moved pytest into requirements-dev.txt.

## 2.0.0

Existing A/B dashboard with Beta updating, four decisions, expected regret,
equivalence, Monte Carlo diagnostics, quadrature, prior sensitivity, robustness
grids and JSON and Markdown reports.
