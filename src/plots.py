"""
Publication-quality figures for the hedging study.

All figures are built with matplotlib only (no seaborn dependency) and follow a
clean, lightly gridded house style. Each ``plot_*`` function returns a
``matplotlib.figure.Figure``; pass it to :func:`save_figure` to write 300-dpi
PNG and vector PDF copies to ``results/figures/``.

Figures
-------
1. ``plot_smile``               : implied vol vs log-moneyness for the skew model.
2. ``plot_pnl_distributions``   : kernel density of daily P&L per delta method.
3. ``plot_variance_by_bucket``  : grouped bar chart of P&L variance by a factor.
4. ``plot_variance_reduction``  : variance reduction (%) vs the flat-vol baseline.
5. ``plot_convergence``         : hedge-error std vs rebalancing frequency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend; safe for notebooks and CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.hedging_sim import DELTA_METHODS, SkewModel

FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"

# Consistent labels and colors for the three delta methods.
_METHOD_LABELS = {
    "flat_vol": "Flat-vol delta",
    "practitioner": "Practitioner delta",
    "smile_adjusted": "Smile-adjusted delta",
}
_METHOD_COLORS = {
    "flat_vol": "#c0392b",  # red   — the naive benchmark
    "practitioner": "#2980b9",  # blue  — industry standard
    "smile_adjusted": "#27ae60",  # green — the proposed hedge
}


def _apply_style(ax: "plt.Axes") -> None:
    """Apply the house grid/spine style to an axis."""
    ax.grid(True, alpha=0.3, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def save_figure(fig: "plt.Figure", name: str, dpi: int = 300) -> Dict[str, Path]:
    """Save a figure as both PNG (raster) and PDF (vector) under results/figures.

    Parameters
    ----------
    fig : matplotlib Figure
    name : str
        File stem (no extension), e.g. 'fig1_smile'.
    dpi : int
        Raster resolution for the PNG.

    Returns
    -------
    dict
        {'png': Path, 'pdf': Path} of the written files.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURES_DIR / f"{name}.png"
    pdf = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return {"png": png, "pdf": pdf}


# ---------------------------------------------------------------------------
# 1. Implied volatility smile
# ---------------------------------------------------------------------------


def plot_smile(
    models: Dict[str, SkewModel],
    k_range: tuple = (-0.20, 0.20),
    n: int = 200,
) -> "plt.Figure":
    """Plot the implied-vol smile (IV vs log-moneyness) for one or more regimes.

    Parameters
    ----------
    models : dict[str, SkewModel]
        Mapping of regime label -> skew model (e.g. the experiment's vol regimes).
    k_range : tuple
        (min, max) log-moneyness to plot.
    n : int
        Number of grid points.

    Returns
    -------
    matplotlib Figure
    """
    k = np.linspace(k_range[0], k_range[1], n)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, model in models.items():
        ax.plot(k, np.asarray(model.iv_from_k(k)) * 100, label=label, linewidth=2)
    ax.axvline(0.0, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Log-moneyness  $k = \\ln(K/S)$")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title("Implied volatility smile (equity skew)")
    ax.legend(title="Vol regime", frameon=False)
    _apply_style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. P&L distributions
# ---------------------------------------------------------------------------


def plot_pnl_distributions(
    samples: pd.DataFrame,
    subset: Optional[Dict[str, str]] = None,
    clip_pct: float = 1.0,
) -> "plt.Figure":
    """Overlaid kernel-density estimates of daily hedged P&L per delta method.

    Parameters
    ----------
    samples : pd.DataFrame
        Long-form P&L with ``method`` and ``pnl`` columns.
    subset : dict, optional
        Optional equality filter, e.g. ``{"moneyness_bucket": "ATM"}``.
    clip_pct : float
        Trim this percentage from each tail (per method) before the KDE so a
        few extreme paths do not dominate the x-range.

    Returns
    -------
    matplotlib Figure
    """
    df = samples
    if subset:
        for col, val in subset.items():
            df = df[df[col] == val]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in DELTA_METHODS:
        x = df.loc[df["method"] == method, "pnl"].to_numpy()
        if x.size == 0:
            continue
        lo, hi = np.percentile(x, [clip_pct, 100 - clip_pct])
        xc = x[(x >= lo) & (x <= hi)]
        kde = stats.gaussian_kde(xc)
        grid = np.linspace(lo, hi, 400)
        ax.plot(
            grid,
            kde(grid),
            label=f"{_METHOD_LABELS[method]}  ($\\sigma$={x.std(ddof=1):.4f})",
            color=_METHOD_COLORS[method],
            linewidth=2,
        )
        ax.fill_between(grid, kde(grid), color=_METHOD_COLORS[method], alpha=0.08)

    ax.axvline(0.0, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Daily hedged P&L per rebalance ($ per option)")
    ax.set_ylabel("Density")
    title = "Distribution of daily delta-hedged P&L"
    if subset:
        title += "  (" + ", ".join(f"{k}={v}" for k, v in subset.items()) + ")"
    ax.set_title(title)
    ax.legend(frameon=False)
    _apply_style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Variance by bucket
# ---------------------------------------------------------------------------


def plot_variance_by_bucket(
    summary: pd.DataFrame,
    by: str = "moneyness_bucket",
    order: Optional[Sequence[str]] = None,
) -> "plt.Figure":
    """Grouped bar chart of mean P&L variance by a factor, one bar per method.

    Parameters
    ----------
    summary : pd.DataFrame
        ``run_experiment`` summary frame.
    by : str
        'moneyness_bucket', 'dte_bucket', or 'vol_regime'.
    order : sequence of str, optional
        Explicit ordering of the factor levels on the x-axis.

    Returns
    -------
    matplotlib Figure
    """
    pivot = summary.pivot_table(
        index=by, columns="method", values="var_pnl", aggfunc="mean"
    )
    if order is not None:
        pivot = pivot.reindex(order)
    methods = [m for m in DELTA_METHODS if m in pivot.columns]

    levels = list(pivot.index)
    x = np.arange(len(levels))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, method in enumerate(methods):
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            pivot[method].to_numpy(),
            width=width,
            label=_METHOD_LABELS[method],
            color=_METHOD_COLORS[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_xlabel(by.replace("_", " "))
    ax.set_ylabel("Mean daily P&L variance")
    ax.set_title(f"Hedging P&L variance by {by.replace('_', ' ')}")
    ax.legend(frameon=False)
    _apply_style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Variance reduction
# ---------------------------------------------------------------------------


def plot_variance_reduction(
    reduction: pd.DataFrame,
    baseline: str = "flat_vol",
) -> "plt.Figure":
    """Bar chart of variance reduction (%) per method vs the baseline.

    Parameters
    ----------
    reduction : pd.DataFrame
        Output of :func:`src.analysis.variance_reduction` (indexed by method,
        with a ``variance_reduction_pct`` column).
    baseline : str
        Baseline method (drawn at 0% for reference).

    Returns
    -------
    matplotlib Figure
    """
    methods = [m for m in DELTA_METHODS if m in reduction.index]
    vals = reduction.loc[methods, "variance_reduction_pct"].to_numpy()
    colors = [_METHOD_COLORS[m] for m in methods]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([_METHOD_LABELS[m] for m in methods], vals, color=colors)
    ax.axhline(0.0, color="grey", linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.annotate(
            f"{v:+.1f}%",
            (bar.get_x() + bar.get_width() / 2, v),
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=10,
        )
    ax.set_ylabel(f"P&L variance reduction vs {_METHOD_LABELS[baseline].lower()} (%)")
    ax.set_title("Hedging improvement by delta variant")
    _apply_style(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Convergence with rebalancing frequency
# ---------------------------------------------------------------------------


def plot_convergence(convergence: pd.DataFrame) -> "plt.Figure":
    """Hedge-error std vs rebalancing frequency, per method (log-log).

    Parameters
    ----------
    convergence : pd.DataFrame
        Columns ``n_steps`` and one column per method holding the std of
        per-step hedged P&L.

    Returns
    -------
    matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in DELTA_METHODS:
        if method not in convergence.columns:
            continue
        ax.loglog(
            convergence["n_steps"],
            convergence[method],
            marker="o",
            label=_METHOD_LABELS[method],
            color=_METHOD_COLORS[method],
        )
    ax.set_xlabel("Rebalances over the option's life")
    ax.set_ylabel("Std. of per-rebalance hedged P&L")
    ax.set_title("Hedging error vs rebalancing frequency")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.3, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig
