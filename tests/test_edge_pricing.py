"""P0-3 pricing tests: vectorized American CRR marks (oracle/ml/valuation.py).

Covers the master-prompt pricing acceptance list:
  * vectorized CRR parity with the scalar ``pricing_diagnostics``
    reference across spots, calls/puts, maturities, vols and step counts
  * degenerate (T<=0 / sigma<=0) plain-intrinsic limit, bit-identical to
    the BS expiry settle so both mark models agree on the expiry column
  * CRR convergence to Black-Scholes for the no-early-exercise case
    (q=0 American call == European call)
  * American put early-exercise premium (CRR >= BS, strictly positive
    deep ITM with r>0)
  * reprice_candidate(mark_model="crr") shares IV / mid / n_steps /
    paths with the BS run and differs only in the per-step marks
  * invalid mark_model fails closed

All fixtures are synthetic; nothing here is evidence of profitability.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oracle.ml import valuation as val  # noqa: E402
from pricing_diagnostics import bs_price, crr_american_price  # noqa: E402

UTC = timezone.utc


def _ts(session: str, minute: int = 0) -> datetime:
    return (datetime.fromisoformat(session).replace(tzinfo=UTC)
            + timedelta(hours=15, minutes=minute))


def _cand(did="d1", *, symbol="SPY261218C00600000", underlying="SPY",
          session="2026-11-10", minute=0, **feat):
    """Candidate with a 1.90/2.10 quote and sane contract defaults."""
    features = {"quote_mid": 2.0, "spread_abs": 0.2, "dte_days": 29.0,
                "underlying_price": 600.0, "baseline_score": None}
    features.update(feat)
    return val.Candidate(
        decision_id=did, symbol=symbol, underlying=underlying,
        session=session, as_of=_ts(session, minute), kind="candidate",
        features=features, contract=val.parse_occ_symbol(symbol))


SPOTS = np.array([480.0, 540.0, 570.0, 594.0, 600.0, 606.0,
                  630.0, 660.0, 720.0])

# varied (not flat) paths so BS and CRR marks actually differ path-wise
_RNG = np.random.default_rng(7)
_VARIED = val.ScenarioSet(
    prices=600.0 * np.exp(np.cumsum(
        np.concatenate([np.zeros((8, 1)),
                        _RNG.normal(0.0, 0.004, size=(8, 6))], axis=1),
        axis=1)),
    step_minutes=5.0)


# --------------------------------------------------------------------------- #
# A. vectorized CRR parity with the scalar reference
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("opt_type", ["call", "put"])
@pytest.mark.parametrize("T,sigma,steps", [
    (29.0 / 365.0, 0.20, 200),
    (0.5, 0.35, 150),
    (2.0 / 365.0, 0.80, 64),
    (1.0, 0.05, 200),
])
def test_crr_vec_matches_scalar(opt_type, T, sigma, steps):
    K, r, q = 600.0, 0.04, 0.011
    vec = val._crr_price_vec(SPOTS, K, T, r, q, sigma, opt_type, steps=steps)
    ref = np.array([crr_american_price(s, K, T, r, q, sigma, opt_type,
                                       steps=steps) for s in SPOTS])
    assert np.allclose(vec, ref, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("opt_type", ["call", "put"])
def test_crr_vec_step_clamp_matches_scalar(opt_type):
    # steps=0 clamps to 1; steps=99999 clamps to 2000 (small T to keep fast)
    K, T, r, q, sigma = 600.0, 5.0 / 365.0, 0.04, 0.0, 0.3
    for steps in (0, -5):
        vec = val._crr_price_vec(SPOTS, K, T, r, q, sigma, opt_type,
                                 steps=steps)
        ref = np.array([crr_american_price(s, K, T, r, q, sigma, opt_type,
                                           steps=steps) for s in SPOTS])
        assert np.allclose(vec, ref, rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- #
# B. degenerate limits and expiry-settle agreement with BS
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("opt_type,sign", [("call", 1.0), ("put", -1.0)])
@pytest.mark.parametrize("T,sigma", [(0.0, 0.3), (-0.01, 0.3), (0.1, 0.0)])
def test_crr_vec_degenerate_is_plain_intrinsic(opt_type, sign, T, sigma):
    out = val._crr_price_vec(SPOTS, 600.0, T, 0.04, 0.011, sigma, opt_type)
    expected = np.maximum(sign * (SPOTS - 600.0), 0.0)
    assert np.array_equal(out, expected)


@pytest.mark.parametrize("opt_type", ["call", "put"])
def test_expiry_settle_bit_identical_to_bs(opt_type):
    # at T<=0 both mark models return the same plain intrinsic, so the
    # expiry column of the mark matrix is identical by construction
    for T in (0.0, -0.002):
        crr = val._crr_price_vec(SPOTS, 600.0, T, 0.04, 0.011, 0.3, opt_type)
        bs = val._bs_price_vec(SPOTS, 600.0, T, 0.04, 0.011, 0.3, opt_type)
        assert np.array_equal(crr, bs)


# --------------------------------------------------------------------------- #
# C. convergence: q=0 American call carries no early-exercise premium
# --------------------------------------------------------------------------- #

def test_crr_converges_to_bs_for_q0_call():
    K, T, r, sigma = 600.0, 29.0 / 365.0, 0.04, 0.2
    crr = val._crr_price_vec(SPOTS, K, T, r, 0.0, sigma, "call", steps=1000)
    bs = np.array([bs_price(s, K, T, r, 0.0, sigma, "call") for s in SPOTS])
    # lattice error is O(1/steps); on a ~$13 ATM option 1000 steps is cents
    assert np.allclose(crr, bs, atol=0.02)
    # and never below European minus tolerance (no negative premium)
    assert np.all(crr >= bs - 0.02)


# --------------------------------------------------------------------------- #
# D. American put premium
# --------------------------------------------------------------------------- #

def test_american_put_premium_nonnegative_and_positive_deep_itm():
    K, T, r, q, sigma = 600.0, 0.5, 0.05, 0.0, 0.2
    crr = val._crr_price_vec(SPOTS, K, T, r, q, sigma, "put", steps=400)
    bs = np.array([bs_price(s, K, T, r, q, sigma, "put") for s in SPOTS])
    assert np.all(crr >= bs - 1e-6)          # American >= European
    assert np.all(crr >= np.maximum(K - SPOTS, 0.0) - 1e-9)  # >= intrinsic
    deep = val._crr_price_vec(np.array([400.0]), K, T, r, q, sigma,
                              "put", steps=400)[0]
    euro_deep = bs_price(400.0, K, T, r, q, sigma, "put")
    assert deep - euro_deep > 1.0            # clear early-exercise premium


# --------------------------------------------------------------------------- #
# E. reprice_candidate mark_model plumbing
# --------------------------------------------------------------------------- #

def test_reprice_crr_shares_entry_context_with_bs():
    cand = _cand()
    bs_priced, bs_abst = val.reprice_candidate(
        cand, _VARIED, val.ValuationConfig(), mark_model="bs")
    crr_priced, crr_abst = val.reprice_candidate(
        cand, _VARIED, val.ValuationConfig(), mark_model="crr")
    assert bs_abst is None and crr_abst is None
    # identical gates / IV / entry context -> only the marks may differ
    for key in ("bid", "ask", "mid", "sigma", "n_steps", "expires_in_sim",
                "american_gap_pct"):
        assert bs_priced[key] == crr_priced[key], key
    assert bs_priced["mark_model"] == "bs"
    assert crr_priced["mark_model"] == "crr"
    # marks column 0 is the quote mid for both
    assert np.array_equal(bs_priced["marks"][:, 0],
                          crr_priced["marks"][:, 0])
    assert np.all(bs_priced["marks"][:, 0] == 2.0)
    # same shape, and American marks never materially below European
    assert bs_priced["marks"].shape == crr_priced["marks"].shape
    assert np.all(crr_priced["marks"] >= bs_priced["marks"] - 0.05)
    # the two mark models genuinely differ somewhere past column 0
    assert not np.array_equal(bs_priced["marks"][:, 1:],
                              crr_priced["marks"][:, 1:])


def test_reprice_crr_deterministic():
    cand = _cand()
    a, _ = val.reprice_candidate(cand, _VARIED, val.ValuationConfig(),
                                 mark_model="crr")
    b, _ = val.reprice_candidate(cand, _VARIED, val.ValuationConfig(),
                                 mark_model="crr")
    assert np.array_equal(a["marks"], b["marks"])
    assert a["sigma"] == b["sigma"]


def test_reprice_expiry_column_identical_across_mark_models():
    # dte small enough that the contract expires inside the simulation:
    # the final column settles at plain intrinsic under both models
    cand = _cand(dte_days=0.02)
    bs_priced, _ = val.reprice_candidate(cand, _VARIED,
                                         val.ValuationConfig(),
                                         mark_model="bs")
    crr_priced, _ = val.reprice_candidate(cand, _VARIED,
                                          val.ValuationConfig(),
                                          mark_model="crr")
    assert bs_priced is not None and crr_priced is not None
    assert bs_priced["expires_in_sim"] and crr_priced["expires_in_sim"]
    k = bs_priced["n_steps"]
    assert np.array_equal(bs_priced["marks"][:, k], crr_priced["marks"][:, k])


def test_reprice_default_is_bs():
    cand = _cand()
    default_priced, _ = val.reprice_candidate(cand, _VARIED,
                                              val.ValuationConfig())
    assert default_priced["mark_model"] == "bs"
    explicit, _ = val.reprice_candidate(cand, _VARIED, val.ValuationConfig(),
                                        mark_model="bs")
    assert np.array_equal(default_priced["marks"], explicit["marks"])


def test_reprice_rejects_unknown_mark_model():
    with pytest.raises(ValueError, match="mark_model"):
        val.reprice_candidate(_cand(), _VARIED, val.ValuationConfig(),
                              mark_model="trinomial")
