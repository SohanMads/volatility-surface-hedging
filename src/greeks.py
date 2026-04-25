"""
Black-Scholes-Merton pricing and Greeks for European options.

Conventions
-----------
- Continuous dividend yield form (Merton 1973): S is the ex-dividend spot.
- T is time to expiration in years (e.g., 30 days → T = 30/365).
- sigma is the annualized implied or realized volatility (e.g., 0.20 = 20%).
- r and q are continuously compounded annual rates.
- option_type is the string 'call' or 'put' (case-insensitive).

Edge cases handled
------------------
- T == 0: returns intrinsic value / expiration delta.
- sigma == 0: returns intrinsic value / 0-or-1 delta.
"""

import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SQRT_2PI = np.sqrt(2 * np.pi)


def _d1_d2(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> tuple[float, float]:
    """Compute d1 and d2 from the BSM formula."""
    vol_sqrt_T = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    """Black-Scholes-Merton option price.

    Parameters
    ----------
    S : float
        Current underlying spot price.
    K : float
        Option strike price.
    T : float
        Time to expiration in years. If T <= 0, returns intrinsic value.
    r : float
        Continuously compounded risk-free rate (annual).
    q : float
        Continuously compounded dividend yield (annual).
    sigma : float
        Annualized volatility. If sigma <= 0, returns intrinsic value.
    option_type : str
        'call' or 'put' (case-insensitive).

    Returns
    -------
    float
        Option price.

    Examples
    --------
    >>> round(bs_price(42, 40, 0.5, 0.1, 0.0, 0.2, 'call'), 3)
    4.759
    """
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # Intrinsic value at expiration or zero vol
    if T <= 0 or sigma <= 0:
        if otype == "call":
            return float(max(S - K, 0.0))
        return float(max(K - S, 0.0))

    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    disc_K = K * np.exp(-r * T)
    disc_S = S * np.exp(-q * T)

    if otype == "call":
        return float(disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2))
    return float(disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1))


def bs_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    """Black-Scholes-Merton delta (∂V/∂S).

    Parameters
    ----------
    S : float
        Underlying spot price.
    K : float
        Strike price.
    T : float
        Time to expiration in years.
    r : float
        Continuously compounded risk-free rate.
    q : float
        Continuously compounded dividend yield.
    sigma : float
        Annualized volatility.
    option_type : str
        'call' or 'put' (case-insensitive).

    Returns
    -------
    float
        Delta. Call delta ∈ [0, 1]; put delta ∈ [-1, 0].

    Examples
    --------
    >>> d = bs_delta(100, 100, 0.25, 0.05, 0.0, 0.2, 'call')
    >>> 0.0 <= d <= 1.0
    True
    """
    otype = option_type.lower()
    if otype not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # At expiration: step function
    if T <= 0 or sigma <= 0:
        if otype == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0

    d1, _ = _d1_d2(S, K, T, r, q, sigma)
    disc = np.exp(-q * T)

    if otype == "call":
        return float(disc * norm.cdf(d1))
    return float(disc * (norm.cdf(d1) - 1.0))


def bs_vega(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """Black-Scholes-Merton vega (∂V/∂σ).

    Vega is identical for calls and puts by put-call parity.

    Parameters
    ----------
    S : float
        Underlying spot price.
    K : float
        Strike price.
    T : float
        Time to expiration in years.
    r : float
        Continuously compounded risk-free rate.
    q : float
        Continuously compounded dividend yield.
    sigma : float
        Annualized volatility.

    Returns
    -------
    float
        Vega (price sensitivity per unit change in sigma). Always >= 0.

    Examples
    --------
    >>> bs_vega(100, 100, 1.0, 0.05, 0.0, 0.2) > 0
    True
    """
    if T <= 0 or sigma <= 0:
        return 0.0

    d1, _ = _d1_d2(S, K, T, r, q, sigma)
    return float(S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T))


def bs_gamma(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """Black-Scholes-Merton gamma (∂²V/∂S²).

    Gamma is identical for calls and puts by put-call parity.

    Parameters
    ----------
    S : float
        Underlying spot price.
    K : float
        Strike price.
    T : float
        Time to expiration in years.
    r : float
        Continuously compounded risk-free rate.
    q : float
        Continuously compounded dividend yield.
    sigma : float
        Annualized volatility.

    Returns
    -------
    float
        Gamma. Always >= 0.

    Examples
    --------
    >>> bs_gamma(100, 100, 1.0, 0.05, 0.0, 0.2) > 0
    True
    """
    if T <= 0 or sigma <= 0:
        return 0.0

    d1, _ = _d1_d2(S, K, T, r, q, sigma)
    return float(
        np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    )
