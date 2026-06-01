"""
SPY options data ingestion via yfinance.

IMPORTANT — Data source limitation
------------------------------------
yfinance provides only the *current* option chain (point-in-time snapshot).
It cannot retrieve historical option chains. This module is adequate for:
  - Surface fitting and methodology validation on a single date
  - Smoke-testing the IV solver pipeline

For the full longitudinal hedging experiment (daily chains over 2018–2024),
you must replace load_spy_chain() with a call to:
  - OptionMetrics via WRDS (academic; gold standard for research)
  - ORATS (commercial; excellent data quality, higher cost)
  - CBOE DataShop (raw CBOE settlement data)

Risk-free rate
--------------
We use the 13-week T-bill yield (Yahoo ticker ^IRX) as the risk-free rate.
This is standard for short-dated SPY options and matches the tenors we care
about. The rate is divided by 100 and treated as a continuously compounded
annual rate (approximation; true T-bill discount rates are simple, not
continuous, but the difference is < 1bp for our purposes).

Dividend yield
--------------
We use SPY's trailing 12-month dividend yield from yfinance. SPY dividends
are quarterly; using the trailing yield is a good approximation for options
with DTE > 7. For very short-dated options spanning a dividend ex-date, a
discrete dividend model would be more accurate — flagged as a known limitation.
"""

import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SPY_TICKER = "SPY"
RISK_FREE_TICKER = "^IRX"  # 13-week T-bill yield
DATA_RAW_DIR = Path(__file__).parent.parent / "data" / "raw"


# ---------------------------------------------------------------------------
# Spot and rates
# ---------------------------------------------------------------------------


def get_spy_spot() -> float:
    """Return the current SPY spot price.

    Uses the most recent close price from yfinance (1-day history).

    Returns
    -------
    float
        Current (last close) SPY price.
    """
    spy = yf.Ticker(SPY_TICKER)
    hist = spy.history(period="1d")
    if hist.empty:
        raise RuntimeError("Could not retrieve SPY spot price from yfinance.")
    return float(hist["Close"].iloc[-1])


def get_risk_free_rate() -> float:
    """Return the current 13-week T-bill yield as a decimal annual rate.

    Returns
    -------
    float
        Risk-free rate, e.g. 0.0525 for 5.25%.
    """
    irx = yf.Ticker(RISK_FREE_TICKER)
    hist = irx.history(period="5d")
    if hist.empty:
        raise RuntimeError("Could not retrieve ^IRX from yfinance.")
    return float(hist["Close"].iloc[-1]) / 100.0


def get_dividend_yield() -> float:
    """Return SPY's trailing 12-month dividend yield as a decimal.

    Returns
    -------
    float
        Dividend yield, e.g. 0.013 for 1.3%.
    """
    spy = yf.Ticker(SPY_TICKER)
    info = spy.info
    raw = info.get("trailingAnnualDividendYield") or info.get("dividendYield") or 0.013
    return float(raw)


# ---------------------------------------------------------------------------
# Option chain loading
# ---------------------------------------------------------------------------


def load_spy_chain(expiration_date: str) -> pd.DataFrame:
    """Load the SPY option chain for a given expiration date from yfinance.

    Parameters
    ----------
    expiration_date : str
        Expiration date string as returned by yfinance, e.g. '2024-06-21'.
        Use yf.Ticker('SPY').options to list available dates.

    Returns
    -------
    pd.DataFrame
        Columns: strike, last_price, bid, ask, volume, open_interest,
        implied_volatility, option_type, expiration.
        All prices in USD.

    Notes
    -----
    Raw data is saved to data/raw/ as a parquet file with a timestamp.
    """
    spy = yf.Ticker(SPY_TICKER)

    calls = spy.option_chain(expiration_date).calls.copy()
    puts = spy.option_chain(expiration_date).puts.copy()

    calls["option_type"] = "call"
    puts["option_type"] = "put"

    chain = pd.concat([calls, puts], ignore_index=True)
    chain["expiration"] = expiration_date

    # Standardize column names
    rename_map = {
        "strike": "strike",
        "lastPrice": "last_price",
        "bid": "bid",
        "ask": "ask",
        "volume": "volume",
        "openInterest": "open_interest",
        "impliedVolatility": "implied_volatility_yf",
    }
    chain = chain.rename(columns=rename_map)

    keep = [
        "strike", "last_price", "bid", "ask",
        "volume", "open_interest", "implied_volatility_yf",
        "option_type", "expiration",
    ]
    chain = chain[[c for c in keep if c in chain.columns]]

    # Compute mid-price
    chain["mid_price"] = (chain["bid"] + chain["ask"]) / 2.0

    # Save raw snapshot
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = DATA_RAW_DIR / f"spy_chain_{expiration_date}_{timestamp}.parquet"
    chain.to_parquet(out_path, index=False)

    return chain


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def filter_chain(
    df: pd.DataFrame,
    min_volume: int = 10,
    max_spread_pct: float = 0.10,
) -> pd.DataFrame:
    """Filter option chain for liquid, well-priced options.

    Parameters
    ----------
    df : pd.DataFrame
        Raw chain from load_spy_chain().
    min_volume : int
        Minimum daily volume. Options with volume < min_volume are dropped.
    max_spread_pct : float
        Maximum bid-ask spread as a fraction of mid-price. Options with
        spread > max_spread_pct * mid are dropped (illiquid / wide market).

    Returns
    -------
    pd.DataFrame
        Filtered chain. Rows with zero bid, zero ask, or NaN prices removed.
    """
    df = df.copy()

    # Drop rows with missing or zero prices
    df = df[df["bid"] > 0]
    df = df[df["ask"] > 0]
    df = df.dropna(subset=["bid", "ask", "last_price"])

    # Volume filter (use 0 where NaN — yfinance sometimes returns NaN for volume)
    df["volume"] = df["volume"].fillna(0)
    df = df[df["volume"] >= min_volume]

    # Spread filter
    mid = (df["bid"] + df["ask"]) / 2.0
    spread = df["ask"] - df["bid"]
    df = df[spread / mid.clip(lower=1e-6) <= max_spread_pct]

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_available_expirations() -> list[str]:
    """Return list of available SPY expiration dates from yfinance.

    Returns
    -------
    list of str
        Expiration dates as 'YYYY-MM-DD' strings.
    """
    spy = yf.Ticker(SPY_TICKER)
    return list(spy.options)


def dte_to_years(expiration_date: str, as_of: Optional[datetime.date] = None) -> float:
    """Compute time to expiration in years.

    Parameters
    ----------
    expiration_date : str
        Expiration date as 'YYYY-MM-DD'.
    as_of : datetime.date, optional
        Reference date. Defaults to today.

    Returns
    -------
    float
        DTE / 365.0. Returns 0.0 if already expired.
    """
    if as_of is None:
        as_of = datetime.date.today()
    exp = datetime.date.fromisoformat(expiration_date)
    dte = (exp - as_of).days
    return max(dte / 365.0, 0.0)


# ---------------------------------------------------------------------------
# Historical chains (WRDS / OptionMetrics swap-in point)
# ---------------------------------------------------------------------------

# Canonical schema the rest of the pipeline expects from a historical loader.
# Any real-data backend must return a DataFrame with (at least) these columns
# so that surface.py, hedging_sim.py, and analysis.py work unchanged.
HISTORICAL_CHAIN_COLUMNS = [
    "date",          # observation (trade) date, 'YYYY-MM-DD'
    "expiration",    # option expiration date, 'YYYY-MM-DD'
    "strike",        # strike price (USD)
    "option_type",   # 'call' or 'put'
    "mid_price",     # (bid + ask) / 2 (USD)
    "bid",
    "ask",
    "volume",
    "open_interest",
    "spot",          # underlying close on `date`
    "r",             # risk-free rate (decimal, continuously compounded)
    "q",             # dividend yield (decimal, continuously compounded)
    "T",             # time to expiration in years on `date`
]


def load_historical_chains(
    start: str,
    end: str,
    underlying: str = "SPY",
    source: str = "optionmetrics",
) -> pd.DataFrame:
    """Load daily historical option chains for the longitudinal hedging study.

    This is the real-data swap-in point for the experiment. yfinance only
    returns point-in-time snapshots, so the runnable experiment in
    ``src/hedging_sim.py`` uses Monte Carlo paths instead. To run the
    *empirical* version of Vahamaa (2004) / Hull & White (2017), implement one
    of the backends below so this returns a panel conforming to
    :data:`HISTORICAL_CHAIN_COLUMNS`.

    Suggested backends
    ------------------
    - ``optionmetrics`` (WRDS): query ``optionm.opprcd`` joined with
      ``optionm.secprd`` for the underlying close, plus the WRDS zero-coupon
      yield curve for ``r``. Academic gold standard; survivorship-bias free.
      Use the ``wrds`` Python package:

          import wrds
          db = wrds.Connection(wrds_username=...)
          opt = db.raw_sql(\"\"\"
              SELECT date, exdate AS expiration, strike_price/1000.0 AS strike,
                     cp_flag, best_bid AS bid, best_offer AS ask,
                     volume, open_interest, impl_volatility
              FROM optionm.opprcd
              WHERE secid = %(secid)s AND date BETWEEN %(start)s AND %(end)s
          \"\"\", params={...})

    - ``orats`` : ORATS Data API (commercial). Pull the historical strikes
      endpoint per date and concatenate.
    - ``cboe`` : CBOE DataShop end-of-day option quotes (raw settlement data).

    Once the panel is built, the rest of the pipeline is identical to the
    Monte Carlo version: fit a :class:`src.surface.VolatilitySurface` per
    ``date``, step the hedge forward across consecutive dates, and feed the
    daily P&L to :mod:`src.analysis`.

    Parameters
    ----------
    start, end : str
        Date range, 'YYYY-MM-DD' inclusive.
    underlying : str
        Underlying ticker (default 'SPY').
    source : str
        Backend identifier: 'optionmetrics', 'orats', or 'cboe'.

    Returns
    -------
    pd.DataFrame
        Panel conforming to :data:`HISTORICAL_CHAIN_COLUMNS`.

    Raises
    ------
    NotImplementedError
        Always, until a backend is wired up. See the docstring for the
        recommended WRDS/OptionMetrics query.
    """
    raise NotImplementedError(
        "Historical chain loading requires a paid/academic data backend "
        f"(requested source='{source}'). yfinance provides snapshots only. "
        "See the docstring for the WRDS/OptionMetrics swap-in, or use the "
        "Monte Carlo experiment in src.hedging_sim.run_experiment() for a "
        "fully reproducible run. Expected output schema: "
        f"{HISTORICAL_CHAIN_COLUMNS}."
    )
