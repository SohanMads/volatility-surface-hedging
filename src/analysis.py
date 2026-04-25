"""
Decomposition regressions and summary statistics.

TODO (Session 4)
----------------
After hedging_sim.py produces daily P&L series for each delta method:

1. Compute summary statistics (mean, std, skew, kurtosis of daily P&L)
   separately for flat-vol, practitioner, and smile-adjusted delta.

2. Regression decomposition (Hull & White 2017, Section 4):
     hedging_error_variance ~ moneyness_bucket + dte_bucket + vix_tercile
   OLS with heteroskedasticity-robust standard errors.

3. Pairwise variance ratio tests: does smile-adjusted delta significantly
   reduce P&L variance relative to flat-vol delta?
   Use Levene's test for variance equality.

4. Bootstrap confidence intervals on variance reduction percentages.
"""
