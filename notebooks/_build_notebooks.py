"""Generate notebooks 03 and 04 programmatically with nbformat.

Run once from the repo root:  python notebooks/_build_notebooks.py
This keeps the heavy notebook JSON out of hand-editing and guarantees the
cells stay in sync with the src/ API. Notebooks are executed separately via
nbconvert to populate outputs.
"""

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


# ---------------------------------------------------------------------------
# Notebook 03 — Run the Monte Carlo hedging experiment
# ---------------------------------------------------------------------------

nb03 = new_notebook()
nb03.cells = [
    md(
        """
# Notebook 03 — Daily Delta-Hedging Experiment (Monte Carlo)

**Goal.** Quantify how much daily delta-hedging P&L variance each delta variant
incurs, on a *fully reproducible* Monte Carlo ground truth.

**Why Monte Carlo?** The empirical experiment of Vähämaa (2004) and Hull &
White (2017) needs daily *historical* option chains (OptionMetrics / WRDS).
`yfinance` only returns point-in-time snapshots, so here we simulate the
underlying and a floating implied-vol smile under a controlled model. The
real-data path is wired but not executed — see
`src.data_loader.load_historical_chains` for the WRDS swap-in.

**Ground truth.** Spot follows GBM; an option's implied vol is a skew in
log-moneyness $k=\\ln(K/S)$ that *floats* with spot (sticky moneyness),
$\\sigma(k)=\\sigma_{atm}+bk+ck^2$ with $b<0$ (equity skew). In this world the
smile-adjusted delta is the exact total spot derivative and is therefore the
minimum-variance hedge; practitioner delta omits the $\\nu\\,\\partial\\sigma/\\partial S$
term, and flat-vol delta additionally ignores the skew level.
"""
    ),
    code(
        """
import sys
sys.path.insert(0, '..')

from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from src.hedging_sim import ExperimentConfig, run_experiment, SkewModel
import src.analysis as an
import src.plots as plots

TABLES = Path('..') / 'results' / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 160)
"""
    ),
    md("## 1. Configure and run the experiment"),
    code(
        """
config = ExperimentConfig(
    S0=100.0, r=0.04, q=0.013, option_type='call',
    skew=-0.30, curv=1.0,
    n_paths=4000, seed=12345,
)
config
"""
    ),
    code(
        """
summary, samples = run_experiment(config)
print(f'summary rows: {len(summary)}   |   pooled P&L samples: {len(samples):,}')
summary.head()
"""
    ),
    md(
        """
Each row of `summary` is one (volatility regime × maturity × strike × delta
method) cell. `samples` holds a sub-sampled, long-form panel of per-rebalance
P&L used for distribution plots and variance tests.
"""
    ),
    md("## 2. Distributional summary of daily hedged P&L"),
    code(
        """
stats = an.summary_stats(samples)
stats.to_csv(TABLES / 'table1_pnl_moments.csv')
stats
"""
    ),
    md(
        """
The mean per-rebalance P&L is ~0 for every method (the hedge is unbiased); the
methods differ in **spread**. The heavy negative skew / high kurtosis is the
familiar signature of discretely-hedged gamma risk.
"""
    ),
    md("## 3. Headline result — variance reduction vs the flat-vol benchmark"),
    code(
        """
reduction = an.variance_reduction(summary, baseline='flat_vol')
reduction.to_csv(TABLES / 'table2_variance_reduction.csv')
reduction
"""
    ),
    code(
        """
fig = plots.plot_pnl_distributions(samples, subset={'moneyness_bucket': 'ATM'})
plots.save_figure(fig, 'fig3_pnl_distribution_atm')
fig
"""
    ),
    md(
        """
**Reading the result.** Smile-adjusted delta delivers the smallest P&L
variance. Practitioner delta — which marks the option at its own implied vol
but ignores how that vol moves with spot — does **not** improve on the naive
flat-vol hedge in this floating-smile world: accounting for the *level* of the
smile without its *spot dynamics* is insufficient. The decomposition and
significance tests are in Notebook 04.
"""
    ),
    md(
        """
## 4. Swapping in real data

To run the empirical version, implement a backend in
`src.data_loader.load_historical_chains` (WRDS/OptionMetrics query sketched in
its docstring), fit a `src.surface.VolatilitySurface` per trade date, and step
the same hedge forward across consecutive dates. The analysis and plotting
layers are agnostic to whether the P&L came from Monte Carlo or real chains.
"""
    ),
]

nbf.write(nb03, "notebooks/03_run_hedging.ipynb")


# ---------------------------------------------------------------------------
# Notebook 04 — Results, decomposition, and significance
# ---------------------------------------------------------------------------

nb04 = new_notebook()
nb04.cells = [
    md(
        """
# Notebook 04 — Results: Decomposition & Significance

Final figures and tables for the study. We (1) visualize the floating smile,
(2) decompose hedging-error variance across moneyness, time-to-expiration, and
volatility regime, (3) test whether the smile-adjusted improvement is
statistically significant, and (4) show convergence to a perfect hedge as the
rebalancing frequency rises.
"""
    ),
    code(
        """
import sys
sys.path.insert(0, '..')

from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from src.hedging_sim import (
    ExperimentConfig, run_experiment, SkewModel,
    simulate_gbm_paths, simulate_option_hedge, DELTA_METHODS,
)
import src.analysis as an
import src.plots as plots

TABLES = Path('..') / 'results' / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 160)

config = ExperimentConfig(n_paths=4000, seed=12345)
summary, samples = run_experiment(config)
"""
    ),
    md("## 1. The implied-volatility smile"),
    code(
        """
models = {name: SkewModel(atm_vol=v, skew=config.skew, curv=config.curv)
          for name, v in config.vol_regimes.items()}
fig = plots.plot_smile(models)
plots.save_figure(fig, 'fig1_smile')
fig
"""
    ),
    md("## 2. Variance decomposition by factor"),
    code(
        """
for by, order in [('moneyness_bucket', ['ITM', 'ATM', 'OTM']),
                  ('dte_bucket', ['<30d', '30-60d', '>60d']),
                  ('vol_regime', ['low', 'medium', 'high'])]:
    tbl = an.decompose_by_bucket(summary, by).reindex(order)
    tbl.to_csv(TABLES / f'table3_variance_by_{by}.csv')
    print(f'\\n=== mean daily P&L variance by {by} ===')
    print(tbl.round(5))
"""
    ),
    code(
        """
fig = plots.plot_variance_by_bucket(summary, 'vol_regime', order=['low', 'medium', 'high'])
plots.save_figure(fig, 'fig4_variance_by_regime')
fig
"""
    ),
    md("## 3. Headline variance reduction"),
    code(
        """
reduction = an.variance_reduction(summary, baseline='flat_vol')
fig = plots.plot_variance_reduction(reduction)
plots.save_figure(fig, 'fig5_variance_reduction')
reduction
"""
    ),
    md("## 4. OLS decomposition with robust standard errors (Hull & White 2017, Sec. 4)"),
    code(
        """
ols = an.variance_decomposition_ols(summary, method='smile_adjusted')
ols.to_csv(TABLES / 'table4_ols_decomposition.csv')
ols.round(5)
"""
    ),
    md(
        """
The intercept absorbs the (deep-ITM, <30d, high-regime) reference cell; the
volatility-regime dummies carry the largest, most significant coefficients —
hedging risk is dominated by the level of volatility.
"""
    ),
    md("## 5. Is the improvement statistically significant?"),
    code(
        """
levene = an.levene_variance_test(samples, 'flat_vol', 'smile_adjusted')
boot = an.bootstrap_variance_ratio_ci(samples, 'smile_adjusted', baseline='flat_vol', n_boot=2000)
print("Levene equal-variance test (flat_vol vs smile_adjusted):")
print(f"  statistic = {levene['statistic']:.1f}   p-value = {levene['pvalue']:.2e}")
print(f"  var(flat) = {levene['var_a']:.5f}   var(smile) = {levene['var_b']:.5f}")
print()
print("Bootstrap 95% CI on variance reduction (smile_adjusted vs flat_vol):")
print(f"  point = {boot['point']:.1f}%   CI = [{boot['ci_low']:.1f}%, {boot['ci_high']:.1f}%]")
"""
    ),
    md("## 6. Convergence to a perfect hedge"),
    code(
        """
model = SkewModel(atm_vol=0.20, skew=-0.40, curv=1.0)
rows = []
for n in [12, 21, 63, 126, 252, 504]:
    paths = simulate_gbm_paths(100.0, 0.07, 0.20, 0.25, n, 4000, seed=2024)
    row = {'n_steps': n}
    for method in DELTA_METHODS:
        pnl = simulate_option_hedge(model, paths, 100.0, 0.25, 0.04, 0.013, 'call', method)
        row[method] = pnl.std()
    rows.append(row)
convergence = pd.DataFrame(rows)
convergence.to_csv(TABLES / 'table5_convergence.csv', index=False)

fig = plots.plot_convergence(convergence)
plots.save_figure(fig, 'fig6_convergence')
convergence.round(5)
"""
    ),
    md(
        """
## Conclusion

On a controlled floating-smile ground truth that reproduces the equity skew:

- **Smile-adjusted delta** (practitioner delta $+\\;\\nu\\,\\partial\\sigma/\\partial S$)
  is the minimum-variance hedge, cutting daily P&L variance vs the flat-vol
  benchmark by a statistically significant margin (bootstrap CI excludes 0;
  Levene $p \\ll 0.01$).
- **Practitioner delta** alone does not beat the naive flat-vol hedge here —
  the $\\partial\\sigma/\\partial S$ correction, not the smile *level*, is what
  reduces variance. This is the central message of Hull & White (2017).
- Hedging risk is dominated by the **volatility regime**, then moneyness; the
  smile-adjusted advantage **grows with rebalancing frequency**, converging to a
  perfect hedge as predicted by the total-derivative argument.

The same analysis/plotting code runs unchanged on real OptionMetrics chains
once `load_historical_chains` is implemented.
"""
    ),
]

nbf.write(nb04, "notebooks/04_results.ipynb")
print("wrote notebooks/03_run_hedging.ipynb and notebooks/04_results.ipynb")
