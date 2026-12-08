"""Faint-end cut `mag_max_TRGB`: data loader and selection-model truncation."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from candel.model.utils import log_prob_integrand_window_sel
from candel.util import data_path
from candel_trgb import load_EDD_TRGB
from candel_trgb.model import (TRGBModel,
                               log_prob_integrand_window_sel_truncated)

M_MIN, M_LIM, M_MAX = 22.1, 25.5, 26.0


def _model(mag_max):
    model = object.__new__(TRGBModel)
    model.mag_max_TRGB = mag_max
    return model


def _brute_force(m_true, e, low, high, width, m_max):
    """log int N(y | m_true, e) S(y) Theta(m_max - y) dy by quadrature.

    The hard edges are integration limits, not steps on the grid.
    """
    lo, hi = m_true - 12 * e, min(m_true + 12 * e, m_max)
    if width is None:
        lo, hi = max(lo, low), min(hi, high)
        window = lambda y: 1.0  # noqa: E731
    else:
        window = lambda y: (norm.cdf((high - y) / width)  # noqa: E731
                            - norm.cdf((low - y) / width))
    if hi <= lo:
        return -np.inf
    val = quad(lambda y: norm.pdf(y, m_true, e) * window(y), lo, hi,
               epsabs=0, epsrel=1e-10, limit=200)[0]
    return np.log(val)


def test_mag_max_none_reproduces_current_window_exactly():
    m_true = np.linspace(18.0, 30.0, 97)
    for width in (0.15, 0.94):
        ref = log_prob_integrand_window_sel(
            m_true, 0.12, M_MIN, M_LIM, width)
        got = _model(None)._log_P_mag_window(
            m_true, 0.12, M_MIN, M_LIM, width)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("e, width, m_lim", [
    (0.12, 0.94, 24.06),   # baseline-like soft edge well inside the cut
    (0.12, 0.15, 25.5),    # narrow edge close to the cut
    (0.30, 0.20, 27.0),    # edge beyond the cut: the Heaviside dominates
    (0.12, None, 27.0),    # unsmoothed window
])
def test_truncated_window_matches_quadrature(e, width, m_lim):
    m_true = np.linspace(21.0, 27.5, 27)
    got = np.asarray(_model(M_MAX)._log_P_mag_window(
        m_true, e, M_MIN, m_lim, width))
    ref = np.array([_brute_force(m, e, M_MIN, m_lim, width, M_MAX)
                    for m in m_true])
    np.testing.assert_allclose(np.exp(got), np.exp(ref), atol=2e-6)
    # Relative accuracy where the detection probability is not negligible.
    mask = ref > np.log(1e-4)
    np.testing.assert_allclose(got[mask], ref[mask], atol=1e-3)


def test_cut_lowers_selection_probability_only_near_and_beyond_edge():
    m_true = np.linspace(20.0, 30.0, 201)
    e, width = 0.12, 0.94
    full = np.asarray(log_prob_integrand_window_sel(
        m_true, e, M_MIN, M_LIM, width))
    cut = np.asarray(_model(M_MAX)._log_P_mag_window(
        m_true, e, M_MIN, M_LIM, width))
    assert np.all(cut <= full + 1e-6)
    # Far brighter than the cut the truncation is irrelevant ...
    bright = m_true < M_MAX - 6 * e
    np.testing.assert_allclose(cut[bright], full[bright], atol=1e-6)
    # ... and well beyond it nothing is detected.
    faint = m_true > M_MAX + 6 * e
    assert np.all(cut[faint] < full[faint] - 10)
    # A cut far fainter than the window reproduces the untruncated integral.
    far = np.asarray(_model(40.0)._log_P_mag_window(
        m_true, e, M_MIN, M_LIM, width))
    np.testing.assert_allclose(far, full, atol=1e-6)


def test_selection_integral_drops_by_mass_beyond_cut():
    """The 3D sum over cells loses exactly the mass with m_obs > mag_max."""
    rng = np.random.default_rng(3)
    m_cells = rng.uniform(20.0, 29.0, 5000)
    e, width = 0.12, 0.94
    log_full = np.asarray(log_prob_integrand_window_sel(
        m_cells, e, M_MIN, M_LIM, width))
    log_cut = np.asarray(_model(M_MAX)._log_P_mag_window(
        m_cells, e, M_MIN, M_LIM, width))
    # Mass beyond the cut, by Monte Carlo over the observed magnitude.
    m_obs = m_cells[:, None] + e * rng.standard_normal((5000, 4000))
    window = (norm.cdf((M_LIM - m_obs) / width)
              - norm.cdf((M_MIN - m_obs) / width))
    beyond = np.mean(window * (m_obs > M_MAX), axis=1).sum()
    S_full, S_cut = np.exp(log_full).sum(), np.exp(log_cut).sum()
    assert S_cut < S_full
    np.testing.assert_allclose(S_full - S_cut, beyond, rtol=0.02)


def test_loader_mag_max_drops_faint_hosts():
    root = str(data_path("data", "EDD_TRGB"))
    base = load_EDD_TRGB(root, b_min=10, mag_min_TRGB=22.1)
    cut = load_EDD_TRGB(root, b_min=10, mag_min_TRGB=22.1, mag_max_TRGB=26.0)
    assert len(base["mag"]) == 394
    assert len(cut["mag"]) == 358
    assert np.all(cut["mag"] <= 26.0)
    assert np.sum(base["mag"] > 26.0) == 36
