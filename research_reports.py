"""Small self-contained supplements for the research views."""
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from io import StringIO
from typing import Any

from experiments import Comparison
from utils import APP_VERSION


def summary_rows(result: Comparison) -> list[dict[str, Any]]:
    rows = []
    for item in sorted(result.variants, key=lambda x: -x.best):
        arm = item.arm
        rows.append(dict(variant=arm.name, visitors=arm.visitors, conversions=arm.conversions,
                         observed=item.observed, mean=item.stats.mean, median=item.stats.median,
                         lower95=item.stats.credible_lower, upper95=item.stats.credible_upper,
                         best=item.best, regret=item.regret, best_mc_low=item.best_interval[0],
                         best_mc_high=item.best_interval[1], prior_alpha=arm.prior.alpha,
                         prior_beta=arm.prior.beta, alpha=item.posterior.alpha,
                         beta=item.posterior.beta))
    return rows


def csv_summary(rows: list[dict[str, Any]]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def supplement(title: str, settings: dict, results: dict, note: str) -> dict:
    return dict(report_version="3.0", application="BayesBench", version=APP_VERSION,
                timestamp=datetime.now(timezone.utc).isoformat(), analysis=title,
                assumptions="Independent binary trials, stationary rates and independent Beta priors.",
                limitations=note, settings=settings, results=results)


def comparison_report(result: Comparison) -> dict:
    return supplement("Joint variant comparison",
                      dict(draws=result.draws, seed=result.seed, rope=result.rope,
                           arms=[asdict(x.arm) for x in result.variants]),
                      dict(summary=summary_rows(result), tied_draws=result.tied_draws,
                           ranks=[x.ranks for x in result.variants],
                           matrix=[[asdict(c) for c in row] for row in result.matrix]),
                      "Matrix and ranks follow input order. Joint Monte Carlo with random rank ties. "
                      "Strict row superiority, row minus column effect and row loss. "
                      "Best probability intervals quantify simulation error. Ranking alone is not a deployment rule.")


def comparison_markdown(report: dict) -> str:
    settings = report["settings"]
    lines = ["# BayesBench · Joint variant comparison", "",
             f"Version {report['version']} · {report['timestamp']} UTC",
             f"\n{settings['draws']:,} draws per variant · Seed {settings['seed']} · "
             f"ROPE ±{settings['rope']:.4%} · {report['results']['tied_draws']} draws with ties",
             "", report["assumptions"], "", report["limitations"], "",
             "|Variant|Successes / trials|Prior Beta|Posterior Beta|Mean|95% interval|Best (95% MC bounds)|Regret (pp)|",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["results"]["summary"]:
        lines.append(f"|{r['variant']}|{r['conversions']} / {r['visitors']}|"
                     f"{r['prior_alpha']}, {r['prior_beta']}|{r['alpha']}, {r['beta']}|"
                     f"{r['mean']:.5%}|{r['lower95']:.5%} – {r['upper95']:.5%}|"
                     f"{r['best']:.5%} ({r['best_mc_low']:.5%} – {r['best_mc_high']:.5%})|{100*r['regret']:.6g}|")
    return "\n".join(lines) + "\n"
