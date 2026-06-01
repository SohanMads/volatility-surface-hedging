"""
Tests for the Monte Carlo hedging simulation (src/hedging_sim.py).

Coverage
--------
- SkewModel: scalar/array IV, derivative signs, sticky-moneyness d sigma/dS.
- GBM paths: shape, initial condition, reproducibility, mean/vol recovery.
- delta variants: ordering and the no-skew degenerate case.
- hedging engine: no-skew collapses the three methods; smile-adjusted is the
  minimum-variance hedge and converges to a perfect hedge as rebalancing -> oo.
- run_experiment: schema and the headline variance-reduction result.
"""

import numpy as np
import pytest

from src.greeks import bs_delta, bs_vega
from src.hedging_sim import (
    DELTA_METHODS,
    ExperimentConfig,
    SkewModel,
    delta_for_method,
    dte_bucket,
    moneyness_bucket,
    run_experiment,
    simulate_gbm_paths,
    simulate_option_hedge,
)


# ---------------------------------------------------------------------------
# SkewModel
# ---------------------------------------------------------------------------


class TestSkewModel:
    def test_atm_vol_at_zero_moneyness(self):
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=1.0)
        assert m.iv_from_k(0.0) == pytest.approx(0.20)
        assert m.iv(100.0, 100.0) == pytest.approx(0.20)

    def test_equity_skew_puts_richer_than_calls(self):
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=1.0)
        # OTM put (low strike, k<0) should have higher IV than OTM call (k>0)
        assert m.iv(100.0, 90.0) > m.iv(100.0, 110.0)

    def test_iv_accepts_arrays(self):
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=1.0)
        S = np.array([95.0, 100.0, 105.0])
        out = m.iv(S, 100.0)
        assert out.shape == (3,)
        assert np.all(out > 0)

    def test_vol_floor(self):
        m = SkewModel(atm_vol=0.05, skew=-2.0, curv=0.0, vol_floor=0.02)
        # Strongly negative skew pushes far-OTM-call IV below the floor
        assert m.iv(100.0, 200.0) == pytest.approx(0.02)

    def test_dsigma_dS_sign_floating_smile(self):
        # Equity skew (skew<0): rising spot slides the option down the smile,
        # so d sigma / dS > 0 under sticky moneyness.
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=0.0)
        assert m.dsigma_dS(100.0, 100.0) > 0

    def test_dsigma_dk_matches_finite_difference(self):
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=1.5)
        k, h = 0.05, 1e-6
        fd = (m.iv_from_k(k + h) - m.iv_from_k(k - h)) / (2 * h)
        assert m.dsigma_dk(k) == pytest.approx(fd, rel=1e-4)


# ---------------------------------------------------------------------------
# GBM paths
# ---------------------------------------------------------------------------


class TestGBMPaths:
    def test_shape_and_initial_value(self):
        paths = simulate_gbm_paths(100.0, 0.05, 0.2, 1.0, 252, 500, seed=1)
        assert paths.shape == (500, 253)
        assert np.allclose(paths[:, 0], 100.0)

    def test_reproducible_with_seed(self):
        a = simulate_gbm_paths(100.0, 0.05, 0.2, 1.0, 50, 100, seed=42)
        b = simulate_gbm_paths(100.0, 0.05, 0.2, 1.0, 50, 100, seed=42)
        assert np.array_equal(a, b)

    def test_recovers_drift_and_vol(self):
        S0, mu, sigma, T = 100.0, 0.08, 0.25, 1.0
        paths = simulate_gbm_paths(S0, mu, sigma, T, 252, 60000, seed=3)
        logret = np.log(paths[:, -1] / S0)
        # E[ln S_T/S0] = (mu - 0.5 sigma^2) T ; Var = sigma^2 T
        assert np.mean(logret) == pytest.approx((mu - 0.5 * sigma**2) * T, abs=0.01)
        assert np.std(logret) == pytest.approx(sigma * np.sqrt(T), rel=0.02)

    def test_rejects_bad_dimensions(self):
        with pytest.raises(ValueError):
            simulate_gbm_paths(100.0, 0.05, 0.2, 1.0, 0, 10)


# ---------------------------------------------------------------------------
# Delta variants
# ---------------------------------------------------------------------------


class TestDeltaVariants:
    def test_no_skew_all_methods_equal(self):
        m = SkewModel(atm_vol=0.20, skew=0.0, curv=0.0)
        deltas = [
            delta_for_method(meth, m, 100.0, 105.0, 0.25, 0.04, 0.0, "call")
            for meth in DELTA_METHODS
        ]
        assert deltas[0] == pytest.approx(deltas[1])
        assert deltas[1] == pytest.approx(deltas[2])

    def test_smile_adjusted_equals_practitioner_plus_vega_term(self):
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=1.0)
        S, K, T, r, q = 100.0, 105.0, 0.25, 0.04, 0.0
        sigma = m.iv(S, K)
        expected = bs_delta(S, K, T, r, q, sigma, "call") + bs_vega(
            S, K, T, r, q, sigma
        ) * m.dsigma_dS(S, K)
        got = delta_for_method("smile_adjusted", m, S, K, T, r, q, "call")
        assert got == pytest.approx(expected)

    def test_unknown_method_raises(self):
        m = SkewModel(atm_vol=0.20)
        with pytest.raises(ValueError):
            delta_for_method("bogus", m, 100.0, 100.0, 0.25, 0.04, 0.0, "call")


# ---------------------------------------------------------------------------
# Hedging engine
# ---------------------------------------------------------------------------


class TestHedgingEngine:
    def test_no_skew_methods_give_identical_pnl(self):
        m = SkewModel(atm_vol=0.20, skew=0.0, curv=0.0)
        paths = simulate_gbm_paths(100.0, 0.05, 0.20, 0.25, 63, 1000, seed=5)
        pnls = {
            meth: simulate_option_hedge(m, paths, 100.0, 0.25, 0.04, 0.0, "call", meth)
            for meth in DELTA_METHODS
        }
        assert np.allclose(pnls["flat_vol"], pnls["practitioner"])
        assert np.allclose(pnls["practitioner"], pnls["smile_adjusted"])

    def test_pnl_shape(self):
        m = SkewModel(atm_vol=0.20, skew=-0.3, curv=1.0)
        paths = simulate_gbm_paths(100.0, 0.05, 0.20, 0.25, 30, 200, seed=1)
        pnl = simulate_option_hedge(
            m, paths, 100.0, 0.25, 0.04, 0.0, "call", "flat_vol"
        )
        assert pnl.shape == (200, 30)

    def test_smile_adjusted_is_minimum_variance(self):
        # In a floating-smile world the smile-adjusted delta is the exact total
        # spot derivative, so it must have the lowest per-step P&L variance.
        m = SkewModel(atm_vol=0.20, skew=-0.4, curv=1.0)
        paths = simulate_gbm_paths(100.0, 0.05, 0.20, 0.25, 252, 3000, seed=11)
        variances = {
            meth: simulate_option_hedge(
                m, paths, 100.0, 0.25, 0.04, 0.0, "call", meth
            ).var()
            for meth in DELTA_METHODS
        }
        assert variances["smile_adjusted"] < variances["practitioner"]
        assert variances["smile_adjusted"] < variances["flat_vol"]

    def test_smile_adjusted_converges_to_perfect_hedge(self):
        # Finer rebalancing shrinks the smile-adjusted hedge error faster than
        # practitioner's (which retains the omitted vega term in the limit).
        m = SkewModel(atm_vol=0.20, skew=-0.4, curv=1.0)
        ratios = []
        for n in (63, 504):
            p = simulate_gbm_paths(100.0, 0.05, 0.20, 0.25, n, 3000, seed=9)
            sa = simulate_option_hedge(
                m, p, 100.0, 0.25, 0.04, 0.0, "call", "smile_adjusted"
            )
            pr = simulate_option_hedge(
                m, p, 100.0, 0.25, 0.04, 0.0, "call", "practitioner"
            )
            ratios.append(sa.std() / pr.std())
        assert ratios[1] < ratios[0]


# ---------------------------------------------------------------------------
# Buckets and full experiment
# ---------------------------------------------------------------------------


class TestBuckets:
    def test_moneyness_bucket(self):
        assert moneyness_bucket(0.0) == "ATM"
        assert moneyness_bucket(-0.10) == "ITM"
        assert moneyness_bucket(0.10) == "OTM"

    def test_dte_bucket(self):
        assert dte_bucket(10 / 365) == "<30d"
        assert dte_bucket(45 / 365) == "30-60d"
        assert dte_bucket(120 / 365) == ">60d"


class TestRunExperiment:
    @pytest.fixture(scope="class")
    def result(self):
        cfg = ExperimentConfig(n_paths=400, seed=99)
        return run_experiment(cfg)

    def test_summary_schema(self, result):
        summary, _ = result
        for col in (
            "vol_regime",
            "T",
            "dte_bucket",
            "strike",
            "moneyness_bucket",
            "method",
            "mean_pnl",
            "std_pnl",
            "var_pnl",
            "n_obs",
        ):
            assert col in summary.columns
        # 3 regimes x 3 maturities x 5 strikes x 3 methods
        assert len(summary) == 3 * 3 * 5 * 3

    def test_all_methods_present(self, result):
        summary, samples = result
        assert set(summary["method"]) == set(DELTA_METHODS)
        assert set(samples["method"]) == set(DELTA_METHODS)

    def test_headline_smile_adjusted_best(self, result):
        summary, _ = result
        mean_var = summary.groupby("method")["var_pnl"].mean()
        assert mean_var["smile_adjusted"] < mean_var["flat_vol"]
        assert mean_var["smile_adjusted"] < mean_var["practitioner"]
