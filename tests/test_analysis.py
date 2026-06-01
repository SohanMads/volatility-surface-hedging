"""
Tests for the analysis layer (src/analysis.py).

Uses small hand-built frames where the answer is known in closed form, plus a
tiny end-to-end run of the experiment to exercise the real schema.
"""

import numpy as np
import pandas as pd
import pytest

import src.analysis as an
from src.hedging_sim import DELTA_METHODS, ExperimentConfig, run_experiment


@pytest.fixture
def toy_samples():
    """Three methods with known, increasing spread: flat > practitioner > smile."""
    rng = np.random.default_rng(0)
    n = 5000
    frames = []
    for method, sd in [
        ("flat_vol", 1.0),
        ("practitioner", 0.8),
        ("smile_adjusted", 0.5),
    ]:
        frames.append(
            pd.DataFrame(
                {
                    "method": method,
                    "moneyness_bucket": "ATM",
                    "vol_regime": "high",
                    "pnl": rng.normal(0.0, sd, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def toy_summary():
    """One row per (method) per cell with known var ordering."""
    rows = []
    for regime in ("low", "high"):
        for mb in ("ATM", "OTM"):
            for method, base in [
                ("flat_vol", 1.0),
                ("practitioner", 0.9),
                ("smile_adjusted", 0.6),
            ]:
                rows.append(
                    {
                        "vol_regime": regime,
                        "dte_bucket": "<30d",
                        "moneyness_bucket": mb,
                        "method": method,
                        "var_pnl": base * (2.0 if regime == "high" else 1.0),
                        "n_obs": 1000,
                    }
                )
    return pd.DataFrame(rows)


class TestSummaryStats:
    def test_recovers_known_moments(self, toy_samples):
        out = an.summary_stats(toy_samples)
        assert list(out.index) == list(DELTA_METHODS)
        assert out.loc["flat_vol", "std"] == pytest.approx(1.0, rel=0.05)
        assert out.loc["smile_adjusted", "std"] == pytest.approx(0.5, rel=0.05)
        # near-Gaussian => skew/excess kurtosis ~ 0
        assert abs(out.loc["flat_vol", "skew"]) < 0.2


class TestVarianceReduction:
    def test_baseline_is_zero_and_ordering(self, toy_summary):
        out = an.variance_reduction(toy_summary, baseline="flat_vol")
        assert out.loc["flat_vol", "variance_reduction_pct"] == pytest.approx(0.0)
        # smile var=0.6*avg, flat=1.0*avg -> 40% reduction
        assert out.loc["smile_adjusted", "variance_reduction_pct"] == pytest.approx(
            40.0, rel=1e-6
        )
        assert out.loc["practitioner", "variance_reduction_pct"] == pytest.approx(
            10.0, rel=1e-6
        )

    def test_weighted_matches_unweighted_when_equal_weights(self, toy_summary):
        u = an.variance_reduction(toy_summary)
        w = an.variance_reduction(toy_summary, weight="n_obs")
        assert np.allclose(
            u["variance_reduction_pct"].to_numpy(),
            w["variance_reduction_pct"].to_numpy(),
        )

    def test_bad_baseline_raises(self, toy_summary):
        with pytest.raises(ValueError):
            an.variance_reduction(toy_summary, baseline="nope")


class TestDecompose:
    def test_pivot_shape_and_columns(self, toy_summary):
        out = an.decompose_by_bucket(toy_summary, "moneyness_bucket")
        assert set(out.index) == {"ATM", "OTM"}
        assert list(out.columns) == list(DELTA_METHODS)

    def test_bad_factor_raises(self, toy_summary):
        with pytest.raises(ValueError):
            an.decompose_by_bucket(toy_summary, "not_a_factor")


class TestOLS:
    def test_intercept_only_recovers_mean(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        X = np.ones((4, 1))
        beta, se = an._ols_hc0(y, X)
        assert beta[0] == pytest.approx(2.5)

    def test_decomposition_runs_and_has_intercept(self, toy_summary):
        out = an.variance_decomposition_ols(toy_summary, method="flat_vol")
        assert "intercept" in out.index
        assert {"coef", "std_err", "t_stat"} <= set(out.columns)
        # high regime doubles variance => its dummy coef should be positive
        high = [i for i in out.index if "high" in i]
        assert all(out.loc[h, "coef"] > 0 for h in high)


class TestLevene:
    def test_detects_unequal_variance(self, toy_samples):
        res = an.levene_variance_test(toy_samples, "flat_vol", "smile_adjusted")
        assert res["pvalue"] < 0.01
        assert res["var_ratio"] < 1.0  # smile variance smaller than flat

    def test_subset_filter(self, toy_samples):
        res = an.levene_variance_test(
            toy_samples, "flat_vol", "practitioner", subset={"vol_regime": "high"}
        )
        assert "statistic" in res


class TestBootstrap:
    def test_ci_brackets_point_and_excludes_zero(self, toy_samples):
        res = an.bootstrap_variance_ratio_ci(
            toy_samples, "smile_adjusted", baseline="flat_vol", n_boot=500
        )
        assert res["ci_low"] <= res["point"] <= res["ci_high"]
        assert res["ci_low"] > 0  # genuine, significant reduction


class TestEndToEnd:
    def test_pipeline_on_real_experiment(self):
        summary, samples = run_experiment(ExperimentConfig(n_paths=300, seed=7))
        stats = an.summary_stats(samples)
        red = an.variance_reduction(summary)
        assert red.loc["smile_adjusted", "variance_reduction_pct"] > 0
        assert len(stats) == 3
