"""
Publication-quality figures for the hedging study.

TODO (Session 4)
----------------
Figures planned (matching Hull & White 2017 presentation style):

1. IV smile: implied vol vs. log-moneyness ln(K/S), one panel per expiration.
2. Fitted surface: 3-D surface of IV as function of (K/S, T).
3. Hedging P&L distributions: kernel density for each delta method, overlaid.
4. Variance decomposition: grouped bar chart by (moneyness × DTE × VIX regime).
5. Time-series of variance reduction: rolling 30-day variance ratio,
   smile-adjusted vs flat-vol.

Style conventions:
- Use matplotlib with a clean whitegrid style.
- All axes labeled with units.
- Figures saved to results/figures/ as both PNG (300 dpi) and PDF.
"""
