"""
Daily delta-hedge simulation (Monte Carlo).

Why Monte Carlo
---------------
The full longitudinal experiment of Vahamaa (2004) and Hull & White (2017)
requires daily historical option chains (OptionMetrics / ORATS), which are not
available from yfinance. To produce a *runnable, reproducible* experiment that
exercises the same three delta variants, we simulate the underlying and a
floating implied-volatility smile under a controlled ground truth. This is the
standard way the source papers validate the methodology before taking it to
real data. The data layer (`src/data_loader.py`) keeps a documented WRDS
swap-in point for the real-data version.

Ground-truth model
-------------------
Spot follows geometric Brownian motion:

    dS / S = (mu - q) dt + sigma_R dW

The implied volatility of an option is a deterministic skew in log-moneyness
k = ln(K / S) that *floats* with spot (sticky-moneyness):

    sigma_imp(k) = sigma_atm + b * k + c * k**2          (b < 0 => equity skew)

Because the smile floats, an option's implied vol changes as spot moves even
though its strike is fixed:

    d sigma / dS = (d sigma / dk) * (dk / dS) = (b + 2 c k) * (-1 / S)

In this world the *total* spot derivative of the option value is exactly the
smile-adjusted delta

    Delta_smile = dV/dS|_sigma + (dV/d sigma) * (d sigma / dS),

so smile-adjusted delta is the minimum-variance hedge and should give the
smallest daily P&L variance; practitioner delta omits the second term; flat-vol
delta additionally misprices the skew level. Discrete (daily) rebalancing leaves
a residual gamma/theta P&L for all three methods, so none is exactly perfect --
just as in the empirical papers.

Hedged P&L convention
---------------------
We track a self-financing portfolio that is **short one option** and long
Delta shares, with the residual in a money-market account. Over one step
[t, t+dt] the realized P&L is

    dPi = Delta_t (S_{t+1} - S_t)                 # share price move
        + Delta_t S_t (e^{q dt} - 1)              # dividends on long shares
        - (V_{t+1} - V_t)                         # short option mark-to-market
        + (V_t - Delta_t S_t) (e^{r dt} - 1)      # financing of the net cash

For a perfect continuous hedge dPi -> 0. The primary metric is the variance
(equivalently std) of dPi pooled over rebalancing steps and paths -- smaller is
a better hedge.

References
----------
Vahamaa, S. (2004). Delta hedging with the smile. Financial Markets and
    Portfolio Management, 18(3), 241-255.
Hull, J., & White, A. (2017). Optimal delta hedging for options. Journal of
    Banking & Finance, 82, 180-190.
Derman, E. (1999). When you cannot hedge continuously: the corrections to
    Black-Scholes. Risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.greeks import bs_delta, bs_price, bs_vega

# The three delta variants compared throughout the study.
DELTA_METHODS: Tuple[str, ...] = ("flat_vol", "practitioner", "smile_adjusted")


# ---------------------------------------------------------------------------
# Ground-truth skew model
# ---------------------------------------------------------------------------


@dataclass
class SkewModel:
    """Parametric implied-vol skew in log-moneyness, floating with spot.

    Mirrors the interface of ``surface.VolatilitySurface`` but is fully analytic
    so the simulation has an exact ground truth (no spline noise). Implied vol
    is quoted as a function of log-moneyness k = ln(K / S):

        sigma(k) = atm_vol + skew * k + curv * k**2

    Parameters
    ----------
    atm_vol : float
        At-the-money implied volatility (k = 0).
    skew : float
        Slope d sigma / dk at the money. Negative reproduces the equity skew
        (out-of-the-money puts richer than out-of-the-money calls).
    curv : float
        Smile curvature (coefficient on k**2). Non-negative for a convex smile.
    vol_floor : float
        Implied vol is floored here to keep pricing well-defined in the wings.
    """

    atm_vol: float
    skew: float = -0.30
    curv: float = 1.0
    vol_floor: float = 0.02

    def iv_from_k(self, k):
        """Implied vol at log-moneyness ``k``, floored at ``vol_floor``.

        Accepts a scalar or a NumPy array of log-moneyness values.
        """
        sigma = self.atm_vol + self.skew * k + self.curv * np.asarray(k) ** 2
        return np.maximum(sigma, self.vol_floor)

    def iv(self, S, K):
        """Implied vol of strike ``K`` at spot ``S`` (sticky moneyness)."""
        return self.iv_from_k(np.log(K / np.asarray(S)))

    def dsigma_dk(self, k):
        """Slope of the smile, d sigma / dk. Scalar or array."""
        return self.skew + 2.0 * self.curv * np.asarray(k)

    def dsigma_dS(self, S, K):
        """Spot sensitivity of implied vol under a floating (sticky-moneyness) smile.

        k = ln(K / S) => dk/dS = -1/S, so d sigma / dS = (d sigma / dk) * (-1/S).
        Scalar or array in ``S``.
        """
        S = np.asarray(S)
        k = np.log(K / S)
        return self.dsigma_dk(k) * (-1.0 / S)


# ---------------------------------------------------------------------------
# Three delta variants (operating on a SkewModel ground truth)
# ---------------------------------------------------------------------------


def delta_for_method(
    method: str,
    model: SkewModel,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
) -> float:
    """Return the hedge delta for one of the three variants (scalar convenience).

    - ``flat_vol``      : BS delta at the single ATM vol (ignores the skew).
    - ``practitioner``  : BS delta at the option's own implied vol sigma(k).
    - ``smile_adjusted``: practitioner delta + vega * d sigma / dS.

    The hedging engine uses a vectorized equivalent internally; this function
    documents the definitions and is convenient for tests and notebooks.
    """
    if method == "flat_vol":
        return bs_delta(S, K, T, r, q, model.atm_vol, option_type)

    sigma = model.iv(S, K)
    delta = bs_delta(S, K, T, r, q, sigma, option_type)
    if method == "practitioner":
        return delta
    if method == "smile_adjusted":
        vega = bs_vega(S, K, T, r, q, sigma)
        return delta + vega * model.dsigma_dS(S, K)
    raise ValueError(
        f"unknown delta method '{method}'; expected one of {DELTA_METHODS}"
    )


def _price_delta_vega_vec(
    S: np.ndarray,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: np.ndarray,
    option_type: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized BSM price, delta, and vega over arrays of spot and vol.

    Assumes ``T > 0`` and ``sigma > 0`` (guaranteed by the hedging engine, which
    floors both). Returns ``(price, delta, vega)`` arrays shaped like ``S``.
    """
    sqrt_T = np.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    disc_S = S * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)
    vega = disc_S * pdf_d1 * sqrt_T

    if option_type.lower() == "call":
        price = disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2)
        delta = np.exp(-q * T) * norm.cdf(d1)
    else:
        price = disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1)
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1.0)
    return price, delta, vega


# ---------------------------------------------------------------------------
# Path simulation
# ---------------------------------------------------------------------------


def simulate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate geometric Brownian motion spot paths.

    Parameters
    ----------
    S0 : float
        Initial spot.
    mu : float
        Total annualized drift of log-spot's underlying GBM, i.e. dS/S has
        drift ``mu``. Pass ``r - q`` for the risk-neutral measure or a realized
        drift for the physical measure (the hedging variance is nearly
        drift-insensitive).
    sigma : float
        Realized (path) volatility, annualized.
    T : float
        Horizon in years.
    n_steps : int
        Number of equally spaced rebalancing steps.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int, optional
        Seed for the random generator (reproducibility).

    Returns
    -------
    np.ndarray, shape (n_paths, n_steps + 1)
        Spot paths including the initial column ``S0``.
    """
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1")
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.cumsum(increments, axis=1)
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return S0 * np.exp(log_paths)


# ---------------------------------------------------------------------------
# Single-option hedging simulation
# ---------------------------------------------------------------------------


def simulate_option_hedge(
    model: SkewModel,
    S_paths: np.ndarray,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
    method: str,
    min_T: float = 1.0 / 365.0,
) -> np.ndarray:
    """Run the daily delta hedge for one option across all paths.

    Reprices the option each step at its floating-smile implied vol and rolls
    the self-financing short-option hedge described in the module docstring.

    Parameters
    ----------
    model : SkewModel
        Ground-truth floating smile.
    S_paths : np.ndarray, shape (n_paths, n_steps + 1)
        Spot paths from :func:`simulate_gbm_paths`.
    K, T, r, q : float
        Strike, horizon (years), rate, dividend yield. ``T`` is the option's
        time to expiration at the start of the path; it decays to ~0 at the end.
    option_type : str
        'call' or 'put'.
    method : str
        One of :data:`DELTA_METHODS`.
    min_T : float
        Floor on remaining time to expiration to keep Greeks finite at the
        final step.

    Returns
    -------
    np.ndarray, shape (n_paths, n_steps)
        Per-step hedged P&L ``dPi``.
    """
    n_paths, n_cols = S_paths.shape
    n_steps = n_cols - 1
    dt = T / n_steps

    # Discrete financing / dividend growth factors over one step.
    cash_factor = np.exp(r * dt) - 1.0
    div_factor = np.exp(q * dt) - 1.0

    if method not in DELTA_METHODS:
        raise ValueError(
            f"unknown delta method '{method}'; expected one of {DELTA_METHODS}"
        )

    pnl = np.empty((n_paths, n_steps), dtype=float)

    for t in range(n_steps):
        T_t = max(T - t * dt, min_T)
        T_next = max(T - (t + 1) * dt, min_T)
        S_t = S_paths[:, t]
        S_next = S_paths[:, t + 1]

        # The option is always marked at its true floating-smile implied vol.
        sigma_t = model.iv(S_t, K)
        sigma_next = model.iv(S_next, K)
        V_t, prac_delta_t, vega_t = _price_delta_vega_vec(
            S_t, K, T_t, r, q, sigma_t, option_type
        )
        V_next, _, _ = _price_delta_vega_vec(
            S_next, K, T_next, r, q, sigma_next, option_type
        )

        # Hedge delta depends on the method (only the delta differs, not V).
        if method == "flat_vol":
            atm = np.full_like(S_t, model.atm_vol)
            _, delta_t, _ = _price_delta_vega_vec(S_t, K, T_t, r, q, atm, option_type)
        elif method == "practitioner":
            delta_t = prac_delta_t
        else:  # smile_adjusted
            delta_t = prac_delta_t + vega_t * model.dsigma_dS(S_t, K)

        share_pnl = delta_t * (S_next - S_t)
        div_pnl = delta_t * S_t * div_factor
        option_pnl = -(V_next - V_t)
        cash_pnl = (V_t - delta_t * S_t) * cash_factor
        pnl[:, t] = share_pnl + div_pnl + option_pnl + cash_pnl

    return pnl


# ---------------------------------------------------------------------------
# Bucketing helpers
# ---------------------------------------------------------------------------


def moneyness_bucket(k: float) -> str:
    """Classify log-moneyness ``k = ln(K/S0)`` into ITM / ATM / OTM (call view)."""
    if k < -0.03:
        return "ITM"
    if k > 0.03:
        return "OTM"
    return "ATM"


def dte_bucket(T: float) -> str:
    """Classify time to expiration (years) into short / medium / long DTE."""
    days = T * 365.0
    if days < 30:
        return "<30d"
    if days <= 60:
        return "30-60d"
    return ">60d"


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """Configuration for the Monte Carlo hedging experiment.

    Each (volatility regime x maturity x strike) cell is hedged under all three
    delta methods, producing one row per (cell, method) in the summary table.
    """

    S0: float = 100.0
    r: float = 0.04
    q: float = 0.013
    option_type: str = "call"

    # Strikes expressed as a multiple of S0 (defines moneyness buckets).
    strikes_rel: Tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10)
    # Maturities in years (defines DTE buckets): ~21d, ~45d, ~90d.
    maturities: Tuple[float, ...] = (21 / 365.0, 45 / 365.0, 90 / 365.0)
    # Volatility regimes proxy the VIX terciles in the empirical study.
    vol_regimes: Dict[str, float] = field(
        default_factory=lambda: {"low": 0.12, "medium": 0.18, "high": 0.28}
    )

    # Smile shape (shared across regimes; level set by the regime ATM vol).
    skew: float = -0.30
    curv: float = 1.0
    # Realized path vol relative to the ATM implied vol.
    realized_vol_mult: float = 1.0
    # Physical drift of the underlying (variance is nearly drift-insensitive).
    mu: float = 0.07

    steps_per_year: int = 252
    n_paths: int = 2000
    seed: int = 12345
    # Number of per-step P&L observations to retain per cell for distribution plots.
    sample_size: int = 4000


def run_experiment(
    config: Optional[ExperimentConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full Monte Carlo hedging experiment.

    Parameters
    ----------
    config : ExperimentConfig, optional
        Experiment settings. Defaults to :class:`ExperimentConfig`.

    Returns
    -------
    summary : pd.DataFrame
        One row per (vol_regime, maturity, strike, method) with the moneyness
        and DTE buckets and the mean / std / variance of daily hedged P&L.
    samples : pd.DataFrame
        Long-form sample of per-step P&L (subsampled) with factor columns,
        for distribution plots and variance-equality tests.
    """
    if config is None:
        config = ExperimentConfig()

    rng = np.random.default_rng(config.seed)
    summary_rows: List[dict] = []
    sample_frames: List[pd.DataFrame] = []

    for regime, atm_vol in config.vol_regimes.items():
        model = SkewModel(atm_vol=atm_vol, skew=config.skew, curv=config.curv)
        realized_vol = atm_vol * config.realized_vol_mult

        for T in config.maturities:
            n_steps = max(int(round(config.steps_per_year * T)), 1)
            # One shared path set per (regime, maturity) for a fair comparison
            # across strikes and methods. Independent seed per cell.
            seed = int(rng.integers(0, 2**31 - 1))
            S_paths = simulate_gbm_paths(
                S0=config.S0,
                mu=config.mu,
                sigma=realized_vol,
                T=T,
                n_steps=n_steps,
                n_paths=config.n_paths,
                seed=seed,
            )

            for rel in config.strikes_rel:
                K = config.S0 * rel
                k = np.log(K / config.S0)

                for method in DELTA_METHODS:
                    pnl = simulate_option_hedge(
                        model,
                        S_paths,
                        K,
                        T,
                        config.r,
                        config.q,
                        config.option_type,
                        method,
                    )
                    flat = pnl.reshape(-1)

                    summary_rows.append(
                        {
                            "vol_regime": regime,
                            "atm_vol": atm_vol,
                            "T": T,
                            "dte_bucket": dte_bucket(T),
                            "strike": K,
                            "strike_rel": rel,
                            "log_moneyness": k,
                            "moneyness_bucket": moneyness_bucket(k),
                            "method": method,
                            "mean_pnl": float(np.mean(flat)),
                            "std_pnl": float(np.std(flat, ddof=1)),
                            "var_pnl": float(np.var(flat, ddof=1)),
                            "n_obs": int(flat.size),
                        }
                    )

                    # Subsample per-step P&L for plotting / Levene tests.
                    if flat.size > config.sample_size:
                        idx = rng.choice(flat.size, config.sample_size, replace=False)
                        sample = flat[idx]
                    else:
                        sample = flat
                    sample_frames.append(
                        pd.DataFrame(
                            {
                                "vol_regime": regime,
                                "dte_bucket": dte_bucket(T),
                                "moneyness_bucket": moneyness_bucket(k),
                                "strike_rel": rel,
                                "method": method,
                                "pnl": sample,
                            }
                        )
                    )

    summary = pd.DataFrame(summary_rows)
    samples = pd.concat(sample_frames, ignore_index=True)
    return summary, samples
