# BayesBench

[![Tests](https://github.com/Dharti-Raval/BayesBench/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Dharti-Raval/BayesBench/actions/workflows/tests.yml)

**[Live Demo](https://bayesbench.onrender.com/)** | [Release 3.0.0](https://github.com/Dharti-Raval/BayesBench/releases/tag/v3.0.0) | [Methods](METHODS.md) | [Screenshots](screenshots/README.md) | [MIT license](LICENSE)

BayesBench is a Streamlit application for Bayesian A/B and multi-variant conversion experiments.
It answers three different questions. Which variant is likely to convert better?
Is the difference large enough to matter? How much could a better-informed
decision be worth?

The default experiment compares 140 conversions in 1,250 visits with 185 in
1,230. The A/B rule selects B at the default settings. Try raising A to 230
conversions, changing the equivalence margin or adding a third arm in the
independent comparison workspace.

The free demo may take a minute to wake up after inactivity. Use sample data
in the public app and run BayesBench locally for sensitive experiments.

## Run locally

```sh
git clone https://github.com/Dharti-Raval/BayesBench.git
cd BayesBench
```

Use Python 3.12 for the locally verified setup. CI targets Python 3.11-3.13.
From the project root in Windows PowerShell, use a new environment name if
the one below already exists.

```powershell
python -m venv .venv-local
.\.venv-local\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-local\Scripts\python.exe -m pip check
.\.venv-local\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

For runtime only install `requirements.txt`. On Linux or macOS use
`python3 -m venv .venv-local` and `.venv-local/bin/python` for subsequent commands.
The dashboard needs no paid APIs, database or GPU. Keep sensitive data local.

## Workspaces

Use **Workspace** in the sidebar. Inputs recalculate automatically. The A/B
overview has Load example, Reset and an Advanced settings expander for the seed,
draw count and optional sensitivity and robustness sections.

| View | What to do | What to read |
|---|---|---|
| A/B overview | Enter visitors, conversions, prior, confidence and margin | Posterior summaries, four-action recommendation, uplift distribution, diagnostics, prior sensitivity and threshold grid |
| Variant comparison | Enter 2-10 uniquely named arms, add or remove rows, optionally use individual priors | Joint rank probabilities, best probability, regret and pairwise heatmap with hover details |
| Decision analysis | Specify meaningful effect, conversion value, deployment traffic, cost and follow-up size | Gain, harm, expected net value, opportunity loss, EVPI and EVSI |
| Prediction & priors | Choose A or B, future visitor count and conversion target | Prior and posterior CDFs, predictive counts, mean, interval and target chance |
| Experiment planning | Enter fixed control rate, challenger lift, daily traffic, duration and weights such as `2,1,1` | Decision probability by look, mean duration, conversions and posterior SD |
| Sequential evidence | Append rows like `100,12,100,17` to the current A/B data | Cumulative evidence and recommendation changes |
| Reports | Review the current A/B snapshot | Versioned JSON, rendered Markdown and variant CSV |

The comparison and planning views have separate data from the A/B sidebar.
Planning and comparison use the same research prior controls. Other research
views use the current A/B setup. Save results before resetting or closing a
session.

## Dashboard preview

![BayesBench 3.0.0 A/B overview in light mode, showing the default Choose B result](screenshots/v3/overview-light-desktop.jpg)

| Joint comparison in dark mode | Sequential evidence in light mode |
|---|---|
| [![Joint best probabilities for A, B and C](screenshots/v3/comparison-dark-desktop.jpg)](screenshots/v3/comparison-dark-desktop.jpg) | [![Evidence after three additional synthetic batches](screenshots/v3/sequential-light-desktop.jpg)](screenshots/v3/sequential-light-desktop.jpg) |

The [screenshot gallery](screenshots/README.md) covers all seven workspaces in
light and dark themes at desktop and mobile browser widths. On narrow screens,
open the sidebar with the double chevron to switch workspaces. Swipe wide
report tables horizontally to see additional columns.

## Reading the numbers

A Beta(a,b) prior and s conversions among n visitors give a Beta(a+s,b+n-s)
posterior by multiplying the prior by the binomial likelihood. Means and
variances are analytical. Quantiles use numerical inversion. The prior effective
count a+b controls shrinkage. Try several defensible priors, especially with
little data.

The simulation pairs independent posterior draws. In each draw, rank **all**
arms together and measure the loss against the best rate. The chance of a
higher rate, the chance of a meaningful improvement and the chance of practical
equivalence address different questions. One percentage point (pp) is 0.01
on the probability scale. A lack of evidence for superiority does not establish
equivalence. Expected regret averages the shortfall over all draws.

The default rule checks practical equivalence before directional superiority and
regret. The decision view adds minimum effect and expected net value criteria.
Perfect information is valued against the current best expected utility. Sample
information uses predictive follow-up counts and analytical conditional means.
Prediction integrates uncertainty about conversion rates and new observations.
Planning uses fixed-rate simulated paths and a conservative simultaneous
posterior criterion. Sequential decisions are heuristics.

See [Methods and derivations](METHODS.md) for estimands, prior modeling,
Monte Carlo uncertainty, the quadrature transform, planning and stopping rules,
predictive recurrence and value-of-information formulas.

## Exports and reproducibility

The A/B report retains schema 2.0 with additive diagnostics and an independent
application version. It includes UTC time, raw counts, settings, assumptions,
posterior parameters, recommendation, numerical diagnostics and enabled
sensitivity and robustness sections. New workspaces have separate 3.0 JSON
supplements. Joint comparisons also export Markdown and CSV. Rates in JSON
and CSV are fractions. Utility inputs use one consistent user-chosen currency
or value unit. The CSV files summarize variants and do not replace a full report.

Record the report, Python version and `python -m pip freeze` output together.
The requirements specify ranges. Repeated runs with identical input, seed and
library versions should reproduce numerical results. Timestamps change. Exact
random sequences can change across software releases and with arm order.
The default seed is 42. The original A/B example uses 200,000 draws per arm.

## Tests, benchmarks and architecture

```powershell
.\.venv-local\Scripts\python.exe -m pytest -q
.\.venv-local\Scripts\python.exe benchmark.py
```

Tests cover conjugacy, numerical identities, SciPy distribution comparisons,
EVSI enumeration, joint ranking, decision boundaries, report serialization
and Streamlit interactions. The benchmark repeats the default discrepancy
study across seeds 0-99. It also reports median wall times and Python-traced
allocation peaks. See [Engineering report](ENGINEERING.md) for measurements,
verification scope and the file inventory.

| Modules | Responsibility |
|---|---|
| bayes_engine, decision_engine | Inference, quadrature, diagnostics and four-outcome rule |
| experiments, information | Joint comparisons, priors, utility and sample information |
| forecast, sequential | Predictive counts, design paths and evidence replay |
| sensitivity, robustness | Alternative priors and decision grids |
| utils, reporting, research_reports | Input validation and exports |
| visualizations, research_charts | Plotly views |
| app, research_ui | Streamlit entry point and session-local calculation reuse |

## Limits and future work

- Independent, stationary binary outcomes only. Check assignment quality,
  repeated visitors, seasonality, missing outcomes, interference and drift.
  The model cannot establish causality from biased allocation.
- One to one billion visitors per arm. Beta prior shapes range from 0.05
  to one million. A/B dashboard draws range from 100,000 to two million.
  Forecasts support 100,000 future visitors. Sequential replay accepts 20
  added batches. Planning accepts up to 365 days and one million visitors/day.
- Numerical checks test absolute agreement. Tiny tail masses can underflow.
  Inspect simulation intervals even if a rounded result reads 0% or 100%.
  Increasing draws reduces simulation error without adding experimental data.
- Gross utility assumes fixed deployment traffic, linear conversion value and
  fixed B cost. It excludes experimental cost and delay. Planning probabilities
  depend on the chosen scenario. No frequentist error control is claimed.
- Future work includes design-prior assurance, hierarchical or time-varying
  models, cost-aware stopping, calibrated repeated-look studies and automated
  mobile visual regression tests.

See [Contributing](CONTRIBUTING.md) and [Changelog](CHANGELOG.md).
Released under the [MIT license](LICENSE).
