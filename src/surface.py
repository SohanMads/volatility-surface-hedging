"""
Volatility surface fitting.

TODO (Session 2)
----------------
Fit a parametric or semi-parametric implied volatility surface to the
cross-section of (strike, expiration, IV) observations.

Planned implementations:
  1. SVI (Stochastic Volatility Inspired) slice-by-slice fit:
     w(k) = a + b*(rho*(k-m) + sqrt((k-m)**2 + sigma**2))
     where k = log(K/F), w = sigma_implied**2 * T (total variance).
     Gatheral (2004); arbitrage-free within each time slice.

  2. Cubic spline interpolation in (log-moneyness, time) for ∂σ/∂K needed
     in the smile-adjusted delta calculation.

  3. Local volatility surface via Dupire's formula:
     sigma_loc(K,T)**2 = (∂C/∂T + (r-q)*K*∂C/∂K + q*C) /
                         (0.5 * K**2 * ∂²C/∂K²)
     Derman & Kani (1994); Dupire (1994).

The surface object should support:
  - surface.iv(K, T)   → interpolated implied vol
  - surface.div_ds(K, T) → ∂σ/∂S (needed for smile-adjusted delta)
  - surface.local_vol(K, T) → local vol for MC pricing validation
"""
