"""
Daily delta-hedge simulation.

TODO (Session 3)
----------------
Replicates the hedging experiment design of Vähämaa (2004) and Hull & White
(2017).

For each option in the historical sample:

1. Construct a delta-hedged portfolio at t=0:
     Portfolio = long 1 option + short Delta shares of SPY
   Finance the share position at the risk-free rate.

2. At each daily rebalance:
     a. Compute new delta using one of three methods:
        - flat_vol_delta: delta at a single ATM implied vol (sigma_atm)
        - practitioner_delta: delta at the option's own IV sigma(K, T)
        - smile_adjusted_delta: practitioner delta + vega * (∂σ/∂S)
     b. Trade shares to adjust hedge position.
     c. Record daily P&L = change in option value - delta * change in S
        - adjusted for financing cost on the share position.

3. For each option, compute:
     - Mean daily hedging error (should be near zero for a good hedge)
     - Variance of daily hedging error (primary metric: lower is better)

4. Aggregate and compare variance across the three delta methods, segmented
   by moneyness bucket, DTE bucket, and VIX regime.

Dependencies
------------
- surface.py must be implemented first (needed for ∂σ/∂S in smile-adjusted delta)
- Requires historical option chains (OptionMetrics / ORATS), not yfinance snapshots

Key design decisions (to resolve in Session 3):
  - Transaction costs: excluded (following Vähämaa 2004)
  - Rebalancing: daily at close prices
  - Option price series: use mid-price (bid+ask)/2
  - Financing: continuous compounding at daily T-bill rate
"""
