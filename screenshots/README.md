# BayesBench 3.0.0 screenshot gallery

These 28 JPEGs are unedited browser captures of the running local application.
Each link opens the initial viewport of that workspace. The desktop viewport
was set to 1440 × 1024 CSS pixels and the browser encoded 1441 × 1024 pixels.
Mobile uses a 390 × 844 browser viewport with the sidebar collapsed.
These checks used a resized browser, not physical mobile devices.

| Workspace | Desktop light | Desktop dark | Mobile light | Mobile dark |
|---|---|---|---|---|
| A/B overview | [Light](v3/overview-light-desktop.jpg) | [Dark](v3/overview-dark-desktop.jpg) | [Light](v3/overview-light-mobile.jpg) | [Dark](v3/overview-dark-mobile.jpg) |
| Variant comparison | [Light](v3/comparison-light-desktop.jpg) | [Dark](v3/comparison-dark-desktop.jpg) | [Light](v3/comparison-light-mobile.jpg) | [Dark](v3/comparison-dark-mobile.jpg) |
| Decision analysis | [Light](v3/decision-light-desktop.jpg) | [Dark](v3/decision-dark-desktop.jpg) | [Light](v3/decision-light-mobile.jpg) | [Dark](v3/decision-dark-mobile.jpg) |
| Prediction & priors | [Light](v3/prediction-light-desktop.jpg) | [Dark](v3/prediction-dark-desktop.jpg) | [Light](v3/prediction-light-mobile.jpg) | [Dark](v3/prediction-dark-mobile.jpg) |
| Experiment planning | [Light](v3/planning-light-desktop.jpg) | [Dark](v3/planning-dark-desktop.jpg) | [Light](v3/planning-light-mobile.jpg) | [Dark](v3/planning-dark-mobile.jpg) |
| Sequential evidence | [Light](v3/sequential-light-desktop.jpg) | [Dark](v3/sequential-dark-desktop.jpg) | [Light](v3/sequential-light-mobile.jpg) | [Dark](v3/sequential-dark-mobile.jpg) |
| Reports | [Light](v3/reports-light-desktop.jpg) | [Dark](v3/reports-dark-desktop.jpg) | [Light](v3/reports-light-mobile.jpg) | [Dark](v3/reports-dark-mobile.jpg) |

The captures use the built-in examples. Sequential evidence starts with
the A/B example and adds three synthetic batches in the following order.

| A visitors | A conversions | B visitors | B conversions |
|---:|---:|---:|---:|
| 500 | 95 | 500 | 49 |
| 500 | 78 | 500 | 50 |
| 500 | 90 | 500 | 44 |

The report creation time changes between captures. For verification details,
see the [engineering report](../ENGINEERING.md#browser-and-downloads).

## Archived version 2 screenshots

This directory contains real captures of the BayesBench default example:

- Variant A: 1,250 visitors, 140 conversions.
- Variant B: 1,230 visitors, 185 conversions.
- Shared prior: `Beta(1, 1)`.
- 200,000 Monte Carlo draws per variant, seed 42.

No screenshot is a mockup or a generated placeholder.

## Historical views

| File | View | What it shows |
|---|---|---|
| `dashboard-light.png` | Desktop, light, 1440 x 1100 | Hero, recommendation, metric cards, and reasoning |
| `dashboard-dark.png` | Desktop, dark, 1440 x 1100 | Dark-theme rendering and contrast |
| `dashboard-mobile-light.png` | Mobile, light, 390 x 844 at 2x | Responsive stacked layout |
| `posterior-charts-light.png` | Desktop, light | Result cards and posterior distribution chart |
| `prior-sensitivity-light.png` | Desktop, light | Prior sensitivity summary and zoomed comparison chart |
| `decision-robustness-light.png` | Desktop, light | Prior table, robustness summary, and decision heatmap |

## Capture notes

- Captured from the running app with Playwright driving the installed Chrome browser.
- Playwright is a temporary capture tool, not a project dependency. It is not listed in
  `requirements.txt`.
- Re-capture these views after UI changes. Check light and dark themes, the mobile layout, chart
  labels, and the browser console.

## Optional future captures

- Invalid-input validation state.
- Optional sections disabled in the sidebar.
- A custom highly sensitive prior scenario.
- Downloaded JSON and Markdown reports.
