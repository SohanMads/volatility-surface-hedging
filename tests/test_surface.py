"""
Tests for VolatilitySurface: spline fitting, derivatives, and all three deltas.

We build a synthetic chain with a known parametric smile so we can verify
the surface against ground truth, then check qualitative properties that
must hold for any real equity option surface.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.greeks import bs_delta, bs_vega
from src.surface import VolatilitySurface

# ---------------------------------------------------------------------------
# Synthetic smile factory
# ---------------------------------------------------------------------------

# Parametric smile: sigma(k) = sigma_atm + skew * k + smile * k^2
# With skew < 0 this reproduces the equity skew (lower strikes = higher IV).
_S = 100.0
_SIGMA_ATM = 0.20
_SKEW = -0.10   # negative slope (equity skew in log-moneyness space)
_CONVEXITY = 0.05


def _synthetic_iv(k: float) -> float:
    return _SIGMA_ATM + _SKEW * k + _CONVEXITY * k**2


def _make_chain(
    S: float = _S,
    exp: str = "2025-06-20",
    T: float = 0.5,
    n_calls: int = 12,
    n_puts: int = 12,
    r: float = 0.05,
    q: float = 0.0,
) -> pd.DataFrame:
    """Build a synthetic OTM option chain with a known quadratic smile."""
    k_calls = np.linspace(0.02, 0.30, n_calls)   # OTM calls: k > 0
    k_puts  = np.linspace(-0.30, -0.02, n_puts)   # OTM puts:  k < 0
    rows = []
    for k in k_calls:
        K = S * np.exp(k)
        iv = _synthetic_iv(k)
        rows.append({"strike": K, "iv": iv, "option_type": "call",
                     "expiration": exp, "T": T, "log_moneyness": k})
    for k in k_puts:
        K = S * np.exp(k)
        iv = _synthetic_iv(k)
        rows.append({"strike": K, "iv": iv, "option_type": "put",
                     "expiration": exp, "T": T, "log_moneyness": k})
    return pd.DataFrame(rows)


@pytest.fixture
def surface() -> VolatilitySurface:
    chain = _make_chain()
    return VolatilitySurface(chain, S=_S)


EXP = "2025-06-20"
T = 0.5
R = 0.05
Q = 0.0


# ---------------------------------------------------------------------------
# Spline fitting
# ---------------------------------------------------------------------------

class TestFitting:
    def test_expiration_is_fitted(self, surface):
        assert EXP in surface.expirations

    def test_iv_at_knot_recovers_input(self, surface):
        """Spline interpolates exactly at the knot points used for fitting."""
        for k in np.linspace(-0.28, 0.28, 10):
            K = _S * np.exp(k)
            expected = _synthetic_iv(k)
            got = surface.iv(K, EXP)
            assert abs(got - expected) < 1e-4, (
                f"k={k:.3f}: expected={expected:.4f}, got={got:.4f}"
            )

    def test_iv_missing_expiration_returns_nan(self, surface):
        assert math.isnan(surface.iv(100.0, "1999-01-01"))

    def test_iv_outside_range_returns_nan(self, surface):
        # Strike far outside the knot range (log-moneyness > 0.30 or < -0.30)
        assert math.isnan(surface.iv(1000.0, EXP))
        assert math.isnan(surface.iv(1.0, EXP))

    def test_atm_vol_near_sigma_atm(self, surface):
        """ATM vol (k=0) should recover sigma_atm of the synthetic smile."""
        atm = surface.atm_vol(EXP)
        assert abs(atm - _SIGMA_ATM) < 0.005

    def test_summary_shape(self, surface):
        df = surface.summary()
        assert len(df) == 1
        assert set(df.columns) >= {"expiration", "T", "atm_vol", "atm_skew_dS"}


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------

class TestDerivatives:
    def test_dσ_dk_sign_equity_skew(self, surface):
        """dsigma/dk should be negative at ATM under equity skew (skew < 0)."""
        dkdk = surface.dσ_dk(_S, EXP)
        assert dkdk < 0, f"Expected negative dsigma/dk at ATM, got {dkdk:.4f}"

    def test_dσ_dk_near_analytic(self, surface):
        """Spline dsigma/dk should match analytic derivative of quadratic smile."""
        # Analytic: dsigma/dk = _SKEW + 2*_CONVEXITY*k
        for k in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            K = _S * np.exp(k)
            analytic = _SKEW + 2 * _CONVEXITY * k
            got = surface.dσ_dk(K, EXP)
            assert abs(got - analytic) < 0.01, (
                f"k={k:.2f}: analytic={analytic:.4f}, spline={got:.4f}"
            )

    def test_dσ_dK_relation_to_dσ_dk(self, surface):
        """dsigma/dK = dsigma/dk / K by chain rule."""
        for k in [-0.15, 0.0, 0.15]:
            K = _S * np.exp(k)
            dkdk = surface.dσ_dk(K, EXP)
            dkdK = surface.dσ_dK(K, EXP)
            assert abs(dkdK - dkdk / K) < 1e-10

    def test_dσ_dS_sign_floating_smile(self, surface):
        """dsigma/dS = dsigma/dk * (-1/S).
        Under equity skew (dsigma/dk < 0), dsigma/dS should be positive.
        Intuition: spot rises → option slides to lower moneyness → higher IV part of skew.
        """
        dsds = surface.dσ_dS(_S, EXP)
        assert dsds > 0, f"Expected positive dsigma/dS, got {dsds:.4f}"

    def test_dσ_dS_relation_to_dσ_dk(self, surface):
        """dsigma/dS = dsigma/dk * (-1/S)."""
        K = _S * np.exp(-0.10)  # OTM put territory
        dkdk = surface.dσ_dk(K, EXP)
        dsds = surface.dσ_dS(K, EXP)
        assert abs(dsds - dkdk * (-1.0 / _S)) < 1e-12

    def test_derivatives_nan_outside_range(self, surface):
        assert math.isnan(surface.dσ_dk(5000.0, EXP))
        assert math.isnan(surface.dσ_dS(5000.0, EXP))


# ---------------------------------------------------------------------------
# Three delta variants
# ---------------------------------------------------------------------------

class TestDeltaVariants:
    def test_flat_vol_delta_uses_atm_vol(self, surface):
        """At ATM strike, flat-vol and practitioner delta should be equal
        because the option's own IV == ATM vol at k=0."""
        K_atm = _S  # log-moneyness = 0
        flat = surface.flat_vol_delta(_S, K_atm, T, R, Q, "call", EXP)
        prac = surface.practitioner_delta(_S, K_atm, T, R, Q, "call", EXP)
        # They use the same sigma at ATM, so should be identical
        assert abs(flat - prac) < 0.01

    def test_practitioner_delta_call_bounds(self, surface):
        for k in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            K = _S * np.exp(k)
            d = surface.practitioner_delta(_S, K, T, R, Q, "call", EXP)
            if not math.isnan(d):
                assert 0.0 <= d <= 1.0, f"Call delta={d:.4f} at k={k:.2f}"

    def test_practitioner_delta_put_bounds(self, surface):
        for k in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            K = _S * np.exp(k)
            d = surface.practitioner_delta(_S, K, T, R, Q, "put", EXP)
            if not math.isnan(d):
                assert -1.0 <= d <= 0.0, f"Put delta={d:.4f} at k={k:.2f}"

    def test_smile_adjusted_differs_from_practitioner(self, surface):
        """Smile-adjusted delta must differ from practitioner delta when skew != 0."""
        K = _S * np.exp(-0.10)  # OTM put
        prac  = surface.practitioner_delta(_S, K, T, R, Q, "put", EXP)
        smile = surface.smile_adjusted_delta(_S, K, T, R, Q, "put", EXP)
        assert not math.isnan(prac) and not math.isnan(smile)
        assert abs(smile - prac) > 1e-4, (
            f"Expected smile-adj != practitioner, both = {prac:.4f}"
        )

    def test_smile_adjusted_call_correction_sign(self, surface):
        """Under equity skew + floating smile:
        dsigma/dS > 0, vega > 0 → smile correction is positive.
        So smile-adjusted call delta > practitioner call delta.
        """
        K = _S * np.exp(0.10)  # OTM call
        prac  = surface.practitioner_delta(_S, K, T, R, Q, "call", EXP)
        smile = surface.smile_adjusted_delta(_S, K, T, R, Q, "call", EXP)
        assert smile > prac, (
            f"Expected smile_adj > practitioner for OTM call, "
            f"got smile={smile:.4f}, prac={prac:.4f}"
        )

    def test_smile_adjusted_decomposition(self, surface):
        """Verify smile_adjusted = practitioner_delta + vega * dsigma/dS manually."""
        K = _S * np.exp(-0.15)
        sigma = surface.iv(K, EXP)
        dsds  = surface.dσ_dS(K, EXP)
        manual = (
            bs_delta(_S, K, T, R, Q, sigma, "put")
            + bs_vega(_S, K, T, R, Q, sigma) * dsds
        )
        smile = surface.smile_adjusted_delta(_S, K, T, R, Q, "put", EXP)
        assert abs(smile - manual) < 1e-10

    def test_flat_vol_constant_across_strikes(self, surface):
        """Flat-vol delta uses the same ATM sigma for every strike.
        Verify the effective sigma is the same for two different strikes.
        """
        # Both should use sigma_atm — verified indirectly by checking
        # that the flat-vol delta equals bs_delta(S, K, T, r, q, sigma_atm, type)
        sigma_atm = surface.atm_vol(EXP)
        for k in [-0.20, 0.10]:
            K = _S * np.exp(k)
            flat = surface.flat_vol_delta(_S, K, T, R, Q, "call", EXP)
            expected = bs_delta(_S, K, T, R, Q, sigma_atm, "call")
            assert abs(flat - expected) < 1e-10

    def test_nan_for_missing_expiry(self, surface):
        assert math.isnan(surface.practitioner_delta(_S, _S, T, R, Q, "call", "1999-01-01"))
        assert math.isnan(surface.smile_adjusted_delta(_S, _S, T, R, Q, "call", "1999-01-01"))
        assert math.isnan(surface.flat_vol_delta(_S, _S, T, R, Q, "call", "1999-01-01"))


# ---------------------------------------------------------------------------
# Multi-expiry surface
# ---------------------------------------------------------------------------

class TestMultiExpiry:
    def test_multiple_slices_fitted(self):
        """Surface should fit independently for each expiry."""
        chain1 = _make_chain(exp="2025-06-20", T=0.5)
        chain2 = _make_chain(exp="2025-09-19", T=1.0)
        chain = pd.concat([chain1, chain2], ignore_index=True)
        surface = VolatilitySurface(chain, S=_S)
        assert "2025-06-20" in surface.expirations
        assert "2025-09-19" in surface.expirations
        assert len(surface.expirations) == 2

    def test_insufficient_points_slice_skipped(self):
        """A slice with fewer than 4 OTM points should be silently skipped."""
        chain = _make_chain(exp="2025-06-20", T=0.5, n_calls=2, n_puts=1)
        surface = VolatilitySurface(chain, S=_S)
        assert "2025-06-20" not in surface.expirations
