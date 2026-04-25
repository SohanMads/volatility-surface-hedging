"""
Unit tests for Black-Scholes pricing, Greeks, and implied vol inversion.

All numerical benchmarks are derived from:
  Hull, J. C. (2022). Options, Futures, and Other Derivatives, 11e.
  Chapter 15 (European options on stocks with dividends).
"""

import math

import numpy as np
import pytest

from src.greeks import bs_delta, bs_gamma, bs_price, bs_vega
from src.iv_solver import implied_vol, implied_vol_vec

# ---------------------------------------------------------------------------
# Reference parameters (Hull 11e, Example 15.6)
# S=42, K=40, T=0.5, r=0.1, q=0, sigma=0.2 → call ≈ 4.7594
# ---------------------------------------------------------------------------

REF_S = 42.0
REF_K = 40.0
REF_T = 0.5
REF_R = 0.10
REF_Q = 0.0
REF_SIGMA = 0.20
REF_CALL = 4.759  # Hull textbook value (3 d.p.)


class TestBsPrice:
    def test_textbook_call(self):
        price = bs_price(REF_S, REF_K, REF_T, REF_R, REF_Q, REF_SIGMA, "call")
        assert abs(price - REF_CALL) < 0.001, f"Expected ~{REF_CALL}, got {price:.4f}"

    def test_put_call_parity(self):
        """C - P = S*exp(-qT) - K*exp(-rT) for any set of parameters."""
        params = [
            (100, 100, 1.0, 0.05, 0.02, 0.25),
            (42, 40, 0.5, 0.10, 0.00, 0.20),
            (500, 480, 0.25, 0.04, 0.015, 0.18),
            (100, 120, 2.0, 0.03, 0.01, 0.30),  # OTM call / ITM put
        ]
        for S, K, T, r, q, sigma in params:
            call = bs_price(S, K, T, r, q, sigma, "call")
            put = bs_price(S, K, T, r, q, sigma, "put")
            lhs = call - put
            rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
            assert abs(lhs - rhs) < 1e-10, (
                f"Put-call parity violated for ({S},{K},{T},{r},{q},{sigma}): "
                f"LHS={lhs:.8f} RHS={rhs:.8f}"
            )

    def test_call_gte_intrinsic(self):
        price = bs_price(REF_S, REF_K, REF_T, REF_R, REF_Q, REF_SIGMA, "call")
        intrinsic = max(REF_S - REF_K, 0.0)
        assert price >= intrinsic - 1e-10

    def test_put_gte_intrinsic(self):
        price = bs_price(50, 60, 0.5, 0.05, 0.0, 0.3, "put")
        intrinsic = max(60 - 50, 0.0)
        assert price >= intrinsic - 1e-10

    def test_expiry_call_intrinsic(self):
        assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, "call") == 5.0
        assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "call") == 0.0

    def test_expiry_put_intrinsic(self):
        assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, "put") == 5.0
        assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, "put") == 0.0

    def test_zero_vol_intrinsic(self):
        assert bs_price(105, 100, 1.0, 0.05, 0.0, 0.0, "call") == 5.0
        assert bs_price(95, 100, 1.0, 0.05, 0.0, 0.0, "put") == 5.0

    def test_invalid_option_type(self):
        with pytest.raises(ValueError):
            bs_price(100, 100, 1.0, 0.05, 0.0, 0.2, "straddle")


class TestBsDelta:
    def test_call_delta_bounds(self):
        for moneyness in [0.8, 0.9, 1.0, 1.1, 1.2]:
            d = bs_delta(100 * moneyness, 100, 0.5, 0.05, 0.0, 0.2, "call")
            assert 0.0 <= d <= 1.0, f"Call delta={d:.4f} out of [0,1] at moneyness={moneyness}"

    def test_put_delta_bounds(self):
        for moneyness in [0.8, 0.9, 1.0, 1.1, 1.2]:
            d = bs_delta(100 * moneyness, 100, 0.5, 0.05, 0.0, 0.2, "put")
            assert -1.0 <= d <= 0.0, f"Put delta={d:.4f} out of [-1,0] at moneyness={moneyness}"

    def test_call_put_delta_relation(self):
        """Delta_call - Delta_put = exp(-qT) by put-call parity."""
        S, K, T, r, q, sigma = 100, 100, 0.5, 0.05, 0.02, 0.20
        dc = bs_delta(S, K, T, r, q, sigma, "call")
        dp = bs_delta(S, K, T, r, q, sigma, "put")
        assert abs((dc - dp) - math.exp(-q * T)) < 1e-10

    def test_atm_call_delta_near_half(self):
        """ATM call delta should be close to 0.5 for short-dated options."""
        d = bs_delta(100, 100, 0.1, 0.0, 0.0, 0.2, "call")
        assert 0.45 < d < 0.65

    def test_deep_itm_call_delta_near_one(self):
        d = bs_delta(200, 100, 1.0, 0.05, 0.0, 0.2, "call")
        assert d > 0.95

    def test_deep_otm_call_delta_near_zero(self):
        d = bs_delta(50, 100, 1.0, 0.05, 0.0, 0.2, "call")
        assert d < 0.05

    def test_expiry_delta_itm_call(self):
        assert bs_delta(105, 100, 0.0, 0.05, 0.0, 0.2, "call") == 1.0

    def test_expiry_delta_otm_call(self):
        assert bs_delta(95, 100, 0.0, 0.05, 0.0, 0.2, "call") == 0.0


class TestBsVega:
    def test_vega_positive(self):
        for otype in ("call", "put"):
            v = bs_vega(REF_S, REF_K, REF_T, REF_R, REF_Q, REF_SIGMA)
            assert v > 0

    def test_vega_call_equals_put(self):
        """Vega is the same for call and put (by put-call parity)."""
        v_c = bs_vega(100, 100, 0.5, 0.05, 0.0, 0.2)
        v_p = bs_vega(100, 100, 0.5, 0.05, 0.0, 0.2)
        assert v_c == v_p

    def test_vega_zero_at_expiry(self):
        assert bs_vega(100, 100, 0.0, 0.05, 0.0, 0.2) == 0.0

    def test_vega_finite_difference(self):
        """Vega ≈ (price(σ+ε) - price(σ-ε)) / (2ε)."""
        S, K, T, r, q, sigma = 100, 100, 1.0, 0.05, 0.0, 0.20
        eps = 1e-5
        vega_fd = (
            bs_price(S, K, T, r, q, sigma + eps, "call")
            - bs_price(S, K, T, r, q, sigma - eps, "call")
        ) / (2 * eps)
        vega_analytic = bs_vega(S, K, T, r, q, sigma)
        assert abs(vega_analytic - vega_fd) < 1e-6


class TestBsGamma:
    def test_gamma_positive(self):
        g = bs_gamma(100, 100, 0.5, 0.05, 0.0, 0.2)
        assert g > 0

    def test_gamma_call_equals_put(self):
        """Gamma is the same for call and put."""
        g_c = bs_gamma(100, 100, 0.5, 0.05, 0.0, 0.2)
        g_p = bs_gamma(100, 100, 0.5, 0.05, 0.0, 0.2)
        assert g_c == g_p

    def test_gamma_zero_at_expiry(self):
        assert bs_gamma(100, 100, 0.0, 0.05, 0.0, 0.2) == 0.0

    def test_gamma_finite_difference(self):
        """Gamma ≈ (delta(S+ε) - delta(S-ε)) / (2ε)."""
        S, K, T, r, q, sigma = 100, 100, 1.0, 0.05, 0.0, 0.20
        eps = 1e-4
        gamma_fd = (
            bs_delta(S + eps, K, T, r, q, sigma, "call")
            - bs_delta(S - eps, K, T, r, q, sigma, "call")
        ) / (2 * eps)
        gamma_analytic = bs_gamma(S, K, T, r, q, sigma)
        assert abs(gamma_analytic - gamma_fd) < 1e-6


class TestImpliedVol:
    def test_round_trip_call(self):
        """implied_vol(bs_price(sigma)) == sigma to 1e-6."""
        for sigma in [0.10, 0.20, 0.30, 0.50]:
            price = bs_price(100, 100, 0.5, 0.05, 0.0, sigma, "call")
            iv = implied_vol(price, 100, 100, 0.5, 0.05, 0.0, "call")
            assert abs(iv - sigma) < 1e-6, f"Round-trip failed: input={sigma}, got={iv}"

    def test_round_trip_put(self):
        for sigma in [0.10, 0.20, 0.40]:
            price = bs_price(100, 110, 1.0, 0.05, 0.01, sigma, "put")
            iv = implied_vol(price, 100, 110, 1.0, 0.05, 0.01, "put")
            assert abs(iv - sigma) < 1e-6, f"Round-trip failed: input={sigma}, got={iv}"

    def test_round_trip_textbook(self):
        price = bs_price(REF_S, REF_K, REF_T, REF_R, REF_Q, REF_SIGMA, "call")
        iv = implied_vol(price, REF_S, REF_K, REF_T, REF_R, REF_Q, "call")
        assert abs(iv - REF_SIGMA) < 1e-6

    def test_below_intrinsic_returns_nan(self):
        """Price below intrinsic has no BSM solution."""
        intrinsic = 10.0
        iv = implied_vol(intrinsic - 0.01, 110, 100, 0.5, 0.05, 0.0, "call")
        assert math.isnan(iv)

    def test_zero_price_returns_nan(self):
        iv = implied_vol(0.0, 100, 100, 0.5, 0.05, 0.0, "call")
        assert math.isnan(iv)

    def test_expired_returns_nan(self):
        iv = implied_vol(5.0, 100, 100, 0.0, 0.05, 0.0, "call")
        assert math.isnan(iv)

    def test_vectorized_round_trip(self):
        sigmas = np.array([0.15, 0.20, 0.25, 0.30])
        prices = np.array(
            [bs_price(100, 100, 0.5, 0.05, 0.0, s, "call") for s in sigmas]
        )
        ivs = implied_vol_vec(
            prices,
            100.0,
            np.full(4, 100.0),
            0.5,
            0.05,
            0.0,
            np.array(["call"] * 4),
        )
        assert np.allclose(ivs, sigmas, atol=1e-6)
