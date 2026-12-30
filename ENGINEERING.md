# BayesBench 3.0.0 · Local engineering report

## A. Initial state

The workspace contained version 2.0.0, an MIT license, a Streamlit A/B
application, six test modules, six historical images and a single-version
CI workflow. All 174 baseline tests passed in 37.17 seconds. There was no
.git directory or saved experiment report in the source inventory.

The existing engine implemented conjugate Beta updates, central credible
intervals, independent paired simulation, strict superiority, inclusive ROPE,
regret, a four-action rule, prior and decision sensitivity, quadrature,
Monte Carlo standard errors, Plotly and JSON/Markdown downloads.

The main risks were conversion of nonfinite integrands to zero, endpoint
rounding, undersampling narrow densities on a fixed grid, boundary MCSE
appearing definitive, and descriptions of regret that could be mistaken
for loss conditional on a mistake. Repeated sensitivity calculations and
retained sample arrays increased memory use. No joint ranking, follow-up
valuation or experiment design workflow existed.

## B. Changes

Preserved the original A/B rule and report schema. Raised the application
version to 3.0.0 and updated its one pinned test assertion. No existing
test was removed. Added research workspaces, advanced settings, session-local
reuse, validation, diagnostics, independent references, structured reports
and publication metadata. [Methods](METHODS.md) describes the statistics.
Cumulative curves replace singular endpoint densities. Tiny quantiles can
still round to a boundary.

## C. Verification

| Local Windows Python 3.12.10 | NumPy | SciPy | Plotly | Streamlit | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---:|---:|---:|---:|
| Original environment | 2.5.5 | 1.18.1 | 6.9.0 | 1.68.0 | 246 | 0 | 0 | 34.15 s |
| Clean .venv-check | 2.6.0 | 1.18.1 | 6.9.0 | 1.69.0 | 246 | 0 | 0 | 38.19 s |

Both ran pytest 9.2.0 and passed pip check. The clean environment was created
with python -m venv and installed from requirements-dev.txt. It is ignored.
The original environment was retained.

### Numerical results

Default example, seed 42, 200,000 draws per arm. Estimated P(B>A) was
0.997920 with plug-in MCSE 0.0001018743. The quadrature result was
0.9976968269905075 with combined estimated absolute error 7.77e-11 and
complement sum 1.0000000000000053. The standardized gap was +2.191.
Across all seeds 0 through 99 at the same sample size, mean standardized
gap was +0.0762, sample SD 1.0344, and 5 of 100 absolute gaps exceeded 1.96.
This is compatible with ordinary variation. A single 95% simulation interval
can miss its reference. The study addresses this example, not every parameter
combination.

Other checks include full predictive mass against SciPy, a three-arm
analytical win probability of 11/15, permutation and symmetry properties,
EVSI by summing all outcomes of small balanced experiments, deterministic
planning extremes and highly concentrated Beta rates. Tests use fixed seeds.

### Local measurements

Wall time is the median of five trials for the first two rows and three
trials otherwise. Peak allocations are from a separate tracemalloc call.
Imports, Streamlit rendering, browser memory and process-wide resident
memory are excluded. This was a local benchmark, not a dedicated 8 GB
hardware test.

| Workload | Time | Peak traced MiB |
|---|---:|---:|
| Original A/B plus sensitivity at 200k | 252 ms | 15.28 |
| Updated A/B plus sensitivity at 200k | 163 ms | 10.70 |
| A/B only at 2 million | 338 ms | 61.04 |
| Joint 10 arms at 200k each | 299 ms | 13.49 |
| Two-arm planning, 2,000 paths | 193 ms | 0.38 |

An earlier post-change five-run median was 196 ms with the same 10.70 MiB
peak. Times vary with host load. Run `python benchmark.py` for the current
workloads and seed study. The original baseline used the same example
and call pair before edits.

### Browser and downloads

Launched locally on loopback. The sandboxed listener was unreachable from
the browser. The verified listener used port 8532 outside the sandbox.
Visited all seven workspaces. Confirmed the default Choose B result and
checked comparison input stacking at 390 × 844. The browser reported no
console errors in the inspected session. Downloaded A/B JSON, Markdown
and joint CSV and inspected their contents. The A/B action was choose_b,
and CSV best probabilities were B 0.81708, C 0.18214, A 0.00078.
These downloads preceded final presentation changes. Automated tests
cover the final serializers and controls.

The follow-up browser check covered every workspace in both themes at
1440 × 1024 and 390 × 844 CSS pixels. All 28 combinations rendered with
no horizontal overflow of the main page. The [gallery](screenshots/README.md)
contains the original browser captures. A mobile viewport simulates available
space and does not verify a physical device's touch or browser behavior.

Fixed mismatched colors during dark startup, low-contrast slider values,
oversized mobile headings, clipped chart markers and wide Markdown tables.
The mobile report previously measured 947 pixels across a 380-pixel content
area. Its main scroll width now matches the content area, with wide tables
scrolling independently. After these changes, all 246 tests passed in both
environments (31.74 s clean and 33.05 s original).

## D. Final source inventory

Plus indicates a new file, tilde indicates an edited file, equals indicates
unchanged. Local environments and caches are excluded. No source or user
files were deleted.

```text
bayesbench/
  .github/
    ISSUE_TEMPLATE/numerical.md      +
    workflows/tests.yml              ~
  .streamlit/config.toml             =
  .gitignore                         ~
  README.md                          ~
  METHODS.md                         +
  ENGINEERING.md                     +
  CONTRIBUTING.md                    +
  CHANGELOG.md                       +
  CITATION.cff                       +
  LICENSE                            =
  requirements.txt                   ~
  requirements-dev.txt               +
  pytest.ini                         =
  app.py                             ~
  bayes_engine.py                    ~
  benchmark.py                       +
  decision_engine.py                 ~
  experiments.py                     +
  forecast.py                        +
  information.py                     +
  reporting.py                       ~
  research_charts.py                 +
  research_reports.py                +
  research_ui.py                     +
  robustness.py                      ~
  sensitivity.py                     ~
  sequential.py                      +
  utils.py                           ~
  visualizations.py                  ~
  screenshots/
    README.md                        ~
    v3/ (28 browser JPEGs)           +
    dashboard-dark.png               =
    dashboard-light.png              =
    dashboard-mobile-light.png       =
    decision-robustness-light.png     =
    posterior-charts-light.png       =
    prior-sensitivity-light.png      =
  tests/
    test_app.py                      =
    test_bayes_engine.py             =
    test_decision_engine.py          =
    test_edge_workflows.py           +
    test_information.py              +
    test_research.py                 +
    test_robustness.py               =
    test_sensitivity.py              =
    test_utils.py                    ~
    test_workspaces.py               +
```

## E. Dependencies

No new packages. NumPy, SciPy, Plotly and Streamlit remain runtime requirements.
Pytest moved to development requirements to keep the runtime installation
smaller. No global installation was performed.

## F. Statistical limitations

Independent binary observations, fixed rates and defensible priors are
required. Repeated users, adaptive assignment, seasonality and correlated
outcomes need separate modeling. Numerical tolerance is absolute. Extreme
tails, rare switches, nearly identical effects and decisions near a threshold
need extra care. The current model values a fixed deployment audience with
a single B implementation cost. No general net sampling benefit, design-prior
assurance or repeated-look frequentist error control is claimed.

## G. Publication and execution

See the [README](README.md) for clean installation, testing and execution.
The [CI workflow](https://github.com/Dharti-Raval/BayesBench/actions/workflows/tests.yml)
runs the suite on Ubuntu with Python 3.11, 3.12 and 3.13. The local measurements
above were collected on Windows before publication.

## H. Completion status

| Status | Scope |
|---|---|
| Implemented and verified locally | Original A/B workflow, posterior math, Monte Carlo intervals, quadrature, sensitivity and robustness |
| Implemented and verified locally | Joint 2–10 arm ranks, pairwise matrix, shared and individual priors, variant management and Plotly views |
| Implemented and verified locally | A/B uplift, meaningful gain/harm, linear utility, EVPI and balanced follow-up EVSI |
| Implemented and verified locally | Prior checks, beta-binomial forecasts, fixed-scenario planning and cumulative A/B replay |
| Implemented and verified locally | AppTest navigation, validation and reset, JSON, Markdown, CSV, benchmark and clean Python 3.12 install |
| Implemented and verified locally | Seven workspaces in both themes at desktop and mobile browser widths, with 28 saved screenshots |
| Implemented but not fully verified | Cross-platform rendering and physical mobile devices |
| Not implemented | Standalone HTML export, formal sequential error control, design-prior assurance, multi-arm utility optimization and persistent data storage |
