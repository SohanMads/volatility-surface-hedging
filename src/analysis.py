"""
Decomposition regressions and summary statistics for the hedging study.

Consumes the two frames returned by :func:`src.hedging_sim.run_experiment`:

- ``summary`` : one row per (vol_regime, maturity, strike, method) with the
  mean / std / variance of daily hedged P&L and the moneyness / DTE buckets.
- ``samples`` : long-form per-step P&L with factor columns, for distribution
  statistics and variance-equality tests.

Provides
--------
1. ``summary_stats``            : moments of daily P&L by method.
2. ``variance_reduction``       : % variance reduction of each method vs a baseline.
3. ``decompose_by_bucket``      : variance pivoted by moneyness / DTE / vol regime.
4. ``variance_decomposition_ols``: OLS of P&L variance on factor dummies with
   heteroskedasticity-robust (HC0) standard errors (Hull & White 2017, Sec. 4).
5. ``levene_variance_test``     : test of equal variance between two methods.
6. ``bootstrap_variance_ratio_ci``: bootstrap CI on a variance-reduction ratio.

Only numpy / scipy / pandas are used (no statsmodels dependency).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.hedging_sim import DELTA_METHODS

# Default order for presenting the three delta methods.
_METHOD_ORDER = list(DELTA_METHODS)


# ---------------------------------------------------------------------------
# 1. Summary statistics
# ---------------------------------------------------------------------------


def summary_stats(samples: pd.DataFrame) -> pd.DataFrame:
    """Moments of daily hedged P&L by delta method.

    Parameters
    ----------
    samples : pd.DataFrame
        Long-form P&L with columns ``method`` and ``pnl``.

    Returns
    -------
    pd.DataFrame
        Indexed by method (flat_vol, practitioner, smile_adjusted) with columns
        mean, std, variance, skew, excess_kurtosis, n.
    """
    rows = []
    for method, grp in samples.groupby("method"):
        x = grp["pnl"].to_numpy()
        rows.append(
            {
                "method": method,
                "mean": float(np.mean(x)),
                "std": float(np.std(x, ddof=1)),
                "variance": float(np.var(x, ddof=1)),
                "skew": float(stats.skew(x)),
                "excess_kurtosis": float(stats.kurtosis(x)),  # Fisher (excess)
                "n": int(x.size),
            }
        )
    out = pd.DataFrame(rows).set_index("method")
    return out.reindex([m for m in _METHOD_ORDER if m in out.index])


# ---------------------------------------------------------------------------
# 2. Variance reduction vs a baseline
# ---------------------------------------------------------------------------


def variance_reduction(
    summary: pd.DataFrame,
    baseline: str = "flat_vol",
    weight: Optional[str] = None,
) -> pd.DataFrame:
    """Mean P&L variance per method and its reduction vs a baseline method.

    Parameters
    ----------
    summary : pd.DataFrame
        ``run_experiment`` summary frame (must have ``method`` and ``var_pnl``).
    baseline : str
        Method whose variance defines the 0% reference (default 'flat_vol').
    weight : str, optional
        Column to weight the mean variance by (e.g. 'n_obs'). If None, an
        unweighted mean across cells is used.

    Returns
    -------
    pd.DataFrame
        Per method: mean_variance and variance_reduction_pct (positive = better).
    """
    if weight is None:
        mean_var = summary.groupby("method")["var_pnl"].mean()
    else:
        mean_var = summary.groupby("method")[["var_pnl", weight]].apply(
            lambda g: np.average(g["var_pnl"], weights=g[weight])
        )

    if baseline not in mean_var.index:
        raise ValueError(f"baseline '{baseline}' not present in summary methods")
    base = mean_var[baseline]
    out = pd.DataFrame(
        {
            "mean_variance": mean_var,
            "variance_reduction_pct": 100.0 * (1.0 - mean_var / base),
        }
    )
    return out.reindex([m for m in _METHOD_ORDER if m in out.index])


# ---------------------------------------------------------------------------
# 3. Decomposition by bucket
# ---------------------------------------------------------------------------


def decompose_by_bucket(
    summary: pd.DataFrame,
    by: str,
) -> pd.DataFrame:
    """Mean P&L variance pivoted by a single factor against method.

    Parameters
    ----------
    summary : pd.DataFrame
        ``run_experiment`` summary frame.
    by : str
        One of 'moneyness_bucket', 'dte_bucket', 'vol_regime'.

    Returns
    -------
    pd.DataFrame
        Rows = factor levels, columns = methods, values = mean var_pnl.
    """
    valid = {"moneyness_bucket", "dte_bucket", "vol_regime"}
    if by not in valid:
        raise ValueError(f"`by` must be one of {valid}, got '{by}'")
    pivot = summary.pivot_table(
        index=by, columns="method", values="var_pnl", aggfunc="mean"
    )
    return pivot.reindex(columns=[m for m in _METHOD_ORDER if m in pivot.columns])


# ---------------------------------------------------------------------------
# 4. OLS variance decomposition with robust standard errors
# ---------------------------------------------------------------------------


def _ols_hc0(y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OLS with HC0 (White) heteroskedasticity-robust standard errors.

    Returns ``(beta, se)``. ``X`` must already include an intercept column.
    """
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    # HC0 sandwich: (X'X)^-1 X' diag(e^2) X (X'X)^-1
    meat = X.T @ (X * (resid**2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return beta, se


def variance_decomposition_ols(
    summary: pd.DataFrame,
    method: str = "smile_adjusted",
    factors: Sequence[str] = ("moneyness_bucket", "dte_bucket", "vol_regime"),
) -> pd.DataFrame:
    """Regress per-cell P&L variance on factor dummies (Hull & White 2017, Sec. 4).

    For one delta method, regresses ``var_pnl`` across cells on indicator
    variables for moneyness bucket, DTE bucket, and vol regime, with one level
    of each factor absorbed into the intercept (treatment coding). Reports
    HC0 robust standard errors and t-statistics.

    Parameters
    ----------
    summary : pd.DataFrame
        ``run_experiment`` summary frame.
    method : str
        Which delta method's variance to model.
    factors : sequence of str
        Categorical columns to expand into dummies.

    Returns
    -------
    pd.DataFrame
        One row per coefficient (intercept + dummies): coef, std_err, t_stat.
    """
    df = summary[summary["method"] == method].copy()
    if df.empty:
        raise ValueError(f"no rows for method '{method}'")

    dummies = pd.get_dummies(
        df[list(factors)].astype(str), drop_first=True, dtype=float
    )
    X = np.column_stack([np.ones(len(df)), dummies.to_numpy()])
    names = ["intercept"] + list(dummies.columns)
    y = df["var_pnl"].to_numpy()

    beta, se = _ols_hc0(y, X)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0, beta / se, np.nan)
    return pd.DataFrame({"coef": beta, "std_err": se, "t_stat": t_stat}, index=names)


# ---------------------------------------------------------------------------
# 5. Variance-equality test between two methods
# ---------------------------------------------------------------------------


def levene_variance_test(
    samples: pd.DataFrame,
    method_a: str,
    method_b: str,
    subset: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Levene's test for equal variance of daily P&L between two methods.

    Levene's test is robust to the non-normality of hedging P&L (it is built on
    absolute deviations from the median), unlike the F-test of variances.

    Parameters
    ----------
    samples : pd.DataFrame
        Long-form P&L with ``method`` and ``pnl``.
    method_a, method_b : str
        Methods to compare.
    subset : dict, optional
        Optional equality filter on factor columns, e.g.
        ``{"vol_regime": "high"}``.

    Returns
    -------
    dict
        ``statistic``, ``pvalue``, ``var_a``, ``var_b``, ``var_ratio`` (b/a).
    """
    df = samples
    if subset:
        for col, val in subset.items():
            df = df[df[col] == val]
    a = df.loc[df["method"] == method_a, "pnl"].to_numpy()
    b = df.loc[df["method"] == method_b, "pnl"].to_numpy()
    if a.size == 0 or b.size == 0:
        raise ValueError("one of the method subsets is empty")
    stat, pval = stats.levene(a, b, center="median")
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    return {
        "statistic": float(stat),
        "pvalue": float(pval),
        "var_a": va,
        "var_b": vb,
        "var_ratio": vb / va,
    }


# ---------------------------------------------------------------------------
# 6. Bootstrap CI on variance reduction
# ---------------------------------------------------------------------------


def bootstrap_variance_ratio_ci(
    samples: pd.DataFrame,
    method: str,
    baseline: str = "flat_vol",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 0,
) -> Dict[str, float]:
    """Bootstrap confidence interval for variance reduction of ``method`` vs ``baseline``.

    Resamples each method's pooled daily P&L with replacement and recomputes the
    variance-reduction percentage ``100 * (1 - var_method / var_baseline)`` on
    each resample, returning the percentile CI.

    Parameters
    ----------
    samples : pd.DataFrame
        Long-form P&L with ``method`` and ``pnl``.
    method : str
        Method being evaluated.
    baseline : str
        Reference method.
    n_boot : int
        Number of bootstrap resamples.
    alpha : float
        Two-sided significance level (default 0.05 -> 95% CI).
    seed : int, optional
        RNG seed.

    Returns
    -------
    dict
        ``point`` (observed reduction %), ``ci_low``, ``ci_high``, ``alpha``.
    """
    rng = np.random.default_rng(seed)
    x = samples.loc[samples["method"] == method, "pnl"].to_numpy()
    b = samples.loc[samples["method"] == baseline, "pnl"].to_numpy()
    if x.size == 0 or b.size == 0:
        raise ValueError("method or baseline subset is empty")

    point = 100.0 * (1.0 - np.var(x, ddof=1) / np.var(b, ddof=1))

    reductions = np.empty(n_boot)
    nx, nb = x.size, b.size
    for i in range(n_boot):
        xs = x[rng.integers(0, nx, nx)]
        bs = b[rng.integers(0, nb, nb)]
        reductions[i] = 100.0 * (1.0 - np.var(xs, ddof=1) / np.var(bs, ddof=1))

    lo, hi = np.percentile(reductions, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "alpha": alpha,
    }
