"""
Implied volatility inversion via Brent's method.

For each option, we solve: BSM_price(sigma) - market_price = 0 over sigma.

Design choices
--------------
- Brent's method (scipy.optimize.brentq) is preferred over Newton-Raphson
  because it is globally convergent given a valid bracket, whereas NR can
  diverge for deep ITM or very short-dated options where vega is near zero.
- Return np.nan on failure rather than raising, so bulk vectorized calls
  on noisy market data degrade gracefully (caller can dropna or inspect).
- Vol bracket [VOL_LO, VOL_HI] = [1e-4, 5.0] covers 0.01% to 500% annualized.
  If no solution exists in this range the option is almost certainly mispriced
  or filtered incorrectly (e.g., price below intrinsic).
"""

from typing import Union

import numpy as np
from scipy.optimize import brentq

from src.greeks import bs_price

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VOL_LO: float = 1e-4   # lower bound on implied vol search (0.01%)
VOL_HI: float = 5.0    # upper bound on implied vol search (500%)
_BRENT_XTOL: float = 1e-8
_BRENT_MAXITER: int = 200


# ---------------------------------------------------------------------------
# Single-value solver
# ---------------------------------------------------------------------------


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str,
) -> float:
    """Compute implied volatility by inverting Black-Scholes.

    Uses Brent's method on the interval [VOL_LO, VOL_HI]. Returns np.nan
    if the market price is outside the attainable BSM price range or if
    the root-finding fails for any reason.

    Parameters
    ----------
    market_price : float
        Observed mid-price (or last price) of the option.
    S : float
        Underlying spot price.
    K : float
        Strike price.
    T : float
        Time to expiration in years. If T <= 0, returns np.nan.
    r : float
        Continuously compounded risk-free rate.
    q : float
        Continuously compounded dividend yield.
    option_type : str
        'call' or 'put' (case-insensitive).

    Returns
    -------
    float
        Implied volatility (annualized). np.nan if no solution found.

    Examples
    --------
    >>> from src.greeks import bs_price
    >>> price = bs_price(100, 100, 0.5, 0.05, 0.0, 0.20, 'call')
    >>> abs(implied_vol(price, 100, 100, 0.5, 0.05, 0.0, 'call') - 0.20) < 1e-6
    True
    """
    if T <= 0 or market_price <= 0:
        return np.nan

    def objective(sigma: float) -> float:
        return bs_price(S, K, T, r, q, sigma, option_type) - market_price

    try:
        f_lo = objective(VOL_LO)
        f_hi = objective(VOL_HI)
        # Brent requires opposite signs at the bracket endpoints
        if f_lo * f_hi > 0:
            return np.nan
        return float(
            brentq(objective, VOL_LO, VOL_HI, xtol=_BRENT_XTOL, maxiter=_BRENT_MAXITER)
        )
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# Vectorized solver
# ---------------------------------------------------------------------------


def implied_vol_vec(
    market_prices: np.ndarray,
    S: Union[float, np.ndarray],
    K: np.ndarray,
    T: Union[float, np.ndarray],
    r: Union[float, np.ndarray],
    q: Union[float, np.ndarray],
    option_types: np.ndarray,
) -> np.ndarray:
    """Vectorized implied volatility computation.

    Applies implied_vol element-wise over arrays. All array arguments must
    broadcast to the same shape. Scalar arguments (S, T, r, q) are broadcast
    automatically.

    Parameters
    ----------
    market_prices : np.ndarray, shape (N,)
        Observed option prices.
    S : float or np.ndarray
        Underlying spot price(s).
    K : np.ndarray, shape (N,)
        Strike prices.
    T : float or np.ndarray
        Time(s) to expiration in years.
    r : float or np.ndarray
        Risk-free rate(s).
    q : float or np.ndarray
        Dividend yield(s).
    option_types : np.ndarray of str, shape (N,)
        Array of 'call' or 'put' strings.

    Returns
    -------
    np.ndarray, shape (N,)
        Implied volatilities. np.nan where no solution found.

    Examples
    --------
    >>> import numpy as np
    >>> from src.greeks import bs_price
    >>> sigmas = np.array([0.20, 0.25])
    >>> prices = np.array([bs_price(100, 100, 0.5, 0.05, 0.0, s, 'call') for s in sigmas])
    >>> ivs = implied_vol_vec(prices, 100.0, np.array([100.0, 100.0]),
    ...                       0.5, 0.05, 0.0, np.array(['call', 'call']))
    >>> np.allclose(ivs, sigmas, atol=1e-6)
    True
    """
    market_prices = np.asarray(market_prices, dtype=float)
    K = np.asarray(K, dtype=float)
    option_types = np.asarray(option_types, dtype=str)

    # Broadcast scalars to match K shape
    S_arr = np.broadcast_to(np.asarray(S, dtype=float), K.shape)
    T_arr = np.broadcast_to(np.asarray(T, dtype=float), K.shape)
    r_arr = np.broadcast_to(np.asarray(r, dtype=float), K.shape)
    q_arr = np.broadcast_to(np.asarray(q, dtype=float), K.shape)

    result = np.empty(K.shape, dtype=float)
    for i in range(K.shape[0]):
        result[i] = implied_vol(
            market_prices[i],
            float(S_arr[i]),
            float(K[i]),
            float(T_arr[i]),
            float(r_arr[i]),
            float(q_arr[i]),
            str(option_types[i]),
        )
    return result
