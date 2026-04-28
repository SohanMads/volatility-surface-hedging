"""
Volatility surface fitting using per-slice cubic splines.

Implementation choice: cubic splines (Session 2)
-------------------------------------------------
The surface is parameterized in log-moneyness space: k = ln(K/S). A cubic
spline is fit through the OTM implied vol observations for each expiration
slice. This gives:
  - Smooth interpolation between observed strikes
  - Analytic first derivatives (needed for smile-adjusted delta)
  - Simple, transparent implementation

Known limitation: splines can produce negative local volatility (arbitrage)
if the grid is sparse or noisy. SVI parameterization (Session 3 upgrade)
is arbitrage-free by construction and will replace the spline while
keeping the same interface.

Floating smile assumption
--------------------------
We express IV as sigma(k, T) where k = ln(K/S). When spot S changes, the
smile "floats" with it — a given strike K now sits at a different log-moneyness.
This gives the spot sensitivity needed for the smile-adjusted delta:

    dsigma/dS = dsigma/dk * dk/dS = dsigma/dk * (-1/S)

This is the "sticky moneyness" model. The alternative "sticky strike" model
sets dsigma/dS = 0 and reduces smile-adjusted delta to practitioner delta.

OTM filtering
-------------
We fit using OTM options only (calls for K > S, puts for K < S). Deep ITM
options are illiquid and their implied vols are noisy. The OTM surface
is sufficient because any strike can be expressed as OTM from the opposite
option type via put-call parity.

References
----------
Hull, J., & White, A. (2017). Optimal delta hedging for options.
    Journal of Banking & Finance, 82, 180–190.
Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility
    parameterization. Global Derivatives & Risk Management, Madrid.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from src.greeks import bs_delta, bs_vega

# Minimum OTM options required to fit a cubic spline on a slice
_MIN_POINTS = 4


class VolatilitySurface:
    """Per-slice cubic spline volatility surface.

    Fit once on a chain snapshot; query for IV, derivatives, and all three
    delta variants at any (K, expiration).

    Parameters
    ----------
    chain : pd.DataFrame
        Option chain with columns: strike, iv, option_type, expiration, T.
        iv must already be computed (use iv_solver.implied_vol_vec beforehand).
        T is time to expiration in years.
    S : float
        Spot price at the time the chain was pulled (used to define
        log-moneyness k = ln(K/S) and stored for derivative computations).
    use_otm_only : bool
        If True (default), fit only OTM options: calls for K > S,
        puts for K < S. Recommended — deep ITM options are illiquid.

    Attributes
    ----------
    S : float
        Spot price at fit time.
    expirations : list of str
        Expirations for which a valid spline was fit.
    """

    def __init__(
        self,
        chain: pd.DataFrame,
        S: float,
        use_otm_only: bool = True,
    ) -> None:
        self.S = S
        self._splines: dict[str, CubicSpline] = {}
        self._T_map: dict[str, float] = {}
        self._atm_vols: dict[str, float] = {}
        self._fit(chain, use_otm_only)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _fit(self, chain: pd.DataFrame, use_otm_only: bool) -> None:
        """Fit a cubic spline per expiration slice."""
        df = chain.dropna(subset=["iv"]).copy()
        df = df[df["iv"] > 0]

        if use_otm_only:
            otm_calls = (df["option_type"] == "call") & (df["strike"] > self.S)
            otm_puts  = (df["option_type"] == "put")  & (df["strike"] < self.S)
            df = df[otm_calls | otm_puts]

        df["log_moneyness"] = np.log(df["strike"] / self.S)

        for exp, grp in df.groupby("expiration"):
            grp = grp.sort_values("log_moneyness").drop_duplicates("log_moneyness")
            if len(grp) < _MIN_POINTS:
                continue

            k = grp["log_moneyness"].values
            iv = grp["iv"].values

            self._splines[exp] = CubicSpline(k, iv, extrapolate=False)
            self._T_map[exp] = float(grp["T"].iloc[0])

            # ATM vol: evaluate spline at k=0; if outside knot range use
            # nearest observed IV
            atm_raw = self._splines[exp](0.0)
            if np.isnan(atm_raw):
                atm_raw = grp.iloc[(grp["log_moneyness"].abs()).argsort().iloc[0]]["iv"]
            self._atm_vols[exp] = float(atm_raw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def expirations(self) -> list[str]:
        """Expirations with a successfully fit spline."""
        return sorted(self._splines.keys())

    # ------------------------------------------------------------------
    # IV and derivatives
    # ------------------------------------------------------------------

    def iv(self, K: float, expiration: str) -> float:
        """Interpolated implied volatility at strike K.

        Parameters
        ----------
        K : float
            Strike price.
        expiration : str
            Expiration date string matching one in self.expirations.

        Returns
        -------
        float
            Implied volatility. np.nan if outside the fitted range or
            expiration not available.
        """
        spline = self._splines.get(expiration)
        if spline is None:
            return np.nan
        k = np.log(K / self.S)
        result = float(spline(k))
        return result if not np.isnan(result) else np.nan

    def atm_vol(self, expiration: str) -> float:
        """ATM implied volatility (IV at log-moneyness = 0).

        Parameters
        ----------
        expiration : str

        Returns
        -------
        float
            ATM implied volatility. np.nan if not available.
        """
        return self._atm_vols.get(expiration, np.nan)

    def dσ_dk(self, K: float, expiration: str) -> float:
        """Derivative of IV with respect to log-moneyness k = ln(K/S).

        Parameters
        ----------
        K : float
        expiration : str

        Returns
        -------
        float
            dsigma/dk. Negative for equity skew (lower k → higher IV).
        """
        spline = self._splines.get(expiration)
        if spline is None:
            return np.nan
        k = np.log(K / self.S)
        result = float(spline(k, 1))  # CubicSpline 1st derivative
        return result if not np.isnan(result) else np.nan

    def dσ_dK(self, K: float, expiration: str) -> float:
        """Derivative of IV with respect to absolute strike K.

        dsigma/dK = dsigma/dk * dk/dK = dsigma/dk * (1/K)

        Parameters
        ----------
        K : float
        expiration : str

        Returns
        -------
        float
            dsigma/dK. Negative for equity skew.
        """
        dkdk = self.dσ_dk(K, expiration)
        if np.isnan(dkdk):
            return np.nan
        return dkdk / K

    def dσ_dS(self, K: float, expiration: str) -> float:
        """Derivative of IV with respect to spot S (floating smile assumption).

        Under sticky moneyness, when S moves, the smile floats with it.
        k = ln(K/S), so dk/dS = -1/S, giving:

            dsigma/dS = dsigma/dk * (-1/S)

        For equity skew (dsigma/dk < 0), this is positive: a rising spot
        pushes the option to a lower-vol part of the smile.

        Parameters
        ----------
        K : float
        expiration : str

        Returns
        -------
        float
            dsigma/dS. Positive under equity skew + floating smile.
        """
        dkdk = self.dσ_dk(K, expiration)
        if np.isnan(dkdk):
            return np.nan
        return dkdk * (-1.0 / self.S)

    # ------------------------------------------------------------------
    # Three delta variants
    # ------------------------------------------------------------------

    def flat_vol_delta(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        option_type: str,
        expiration: str,
    ) -> float:
        """Delta computed at a single ATM implied volatility.

        Ignores the smile entirely. The ATM vol is taken from the fitted
        surface at log-moneyness = 0 for this expiration.

        Parameters
        ----------
        S : float
            Current spot (may differ from self.S if queried at a later time).
        K, T, r, q : float
            Standard BSM inputs.
        option_type : str
            'call' or 'put'.
        expiration : str

        Returns
        -------
        float
            Flat-vol delta. np.nan if ATM vol unavailable.
        """
        sigma_atm = self.atm_vol(expiration)
        if np.isnan(sigma_atm):
            return np.nan
        return bs_delta(S, K, T, r, q, sigma_atm, option_type)

    def practitioner_delta(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        option_type: str,
        expiration: str,
    ) -> float:
        """Delta computed at the option's own implied volatility sigma(K, T).

        Standard industry practice. Accounts for the level of the smile at
        this strike but not its slope.

        Parameters
        ----------
        S : float
        K, T, r, q : float
        option_type : str
        expiration : str

        Returns
        -------
        float
            Practitioner delta. np.nan if IV unavailable for this strike.
        """
        sigma = self.iv(K, expiration)
        if np.isnan(sigma):
            return np.nan
        return bs_delta(S, K, T, r, q, sigma, option_type)

    def smile_adjusted_delta(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        q: float,
        option_type: str,
        expiration: str,
    ) -> float:
        """Smile-adjusted delta: practitioner delta + vega * dsigma/dS.

        Accounts for both the level of the smile at this strike and the fact
        that when the spot moves, the effective IV of the option changes
        (because the option slides along the smile). Following Hull &
        White (2017), equation (3):

            Delta_smile = dC/dS|_{sigma fixed} + dC/dsigma * dsigma/dS

        The first term is practitioner delta; the second is the smile
        correction. Under floating smile (sticky moneyness):

            dsigma/dS = dsigma/dk * (-1/S)

        Parameters
        ----------
        S : float
        K, T, r, q : float
        option_type : str
        expiration : str

        Returns
        -------
        float
            Smile-adjusted delta. np.nan if IV or surface slope unavailable.
        """
        sigma = self.iv(K, expiration)
        dsds = self.dσ_dS(K, expiration)
        if np.isnan(sigma) or np.isnan(dsds):
            return np.nan
        delta = bs_delta(S, K, T, r, q, sigma, option_type)
        vega  = bs_vega(S, K, T, r, q, sigma)
        return delta + vega * dsds

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> pd.DataFrame:
        """Return a summary table of fitted slices.

        Returns
        -------
        pd.DataFrame
            One row per fitted expiration: expiration, T, atm_vol,
            atm_skew (dsigma/dS at ATM).
        """
        rows = []
        for exp in self.expirations:
            rows.append(
                {
                    "expiration": exp,
                    "T": self._T_map[exp],
                    "atm_vol": self.atm_vol(exp),
                    "atm_skew_dS": self.dσ_dS(self.S, exp),
                    "atm_skew_dK": self.dσ_dK(self.S, exp),
                }
            )
        return pd.DataFrame(rows)
