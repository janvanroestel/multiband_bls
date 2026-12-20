"""Survey-search features: delta chi^2, rho_star, per-frequency widths, plans, peaks, batch."""

from __future__ import annotations

import numpy as np
import pytest

import multiband_bls as mb
from multiband_bls import (
    DensityPrior,
    SearchConfig,
    bls,
    density_duration_bounds,
    gpu_available,
)

GPU = pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.skipif(
    not gpu_available(), reason="needs CuPy and a CUDA device")])
BACKENDS = ["cpu", GPU]


def _lc(rng, n=300, sigma=0.01, offset=1.0, period=1.7, q=0.05, depth=0.05, baseline=60.0):
    t = np.sort(rng.uniform(0.0, baseline, n))
    y = offset + rng.normal(0.0, sigma, n) - depth * (((t - 0.4) / period) % 1.0 < q)
    return t, y, np.full(n, sigma) * rng.uniform(0.8, 1.2, n)


def _flat_chi2(y, dy):
    w = 1.0 / dy ** 2
    return float(np.sum(w * (y - np.sum(w * y) / w.sum()) ** 2))


def _methods(backend):
    return ("binned", "fast") if backend == "gpu" else ("sparse", "binned", "fast")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sigma, offset, depth", [(1e-3, 1.0, 5e-3), (1e3, 0.0, 5e3),
                                                  (1e-2, 1e6, 3e-2)])
def test_chi2_flat_is_the_flat_model_chi2(backend, sigma, offset, depth):
    rng = np.random.default_rng(5)
    data = _lc(rng, sigma=sigma, offset=offset, depth=depth)
    two = {"g": data, "r": _lc(rng, n=200, sigma=2 * sigma, offset=offset, depth=depth)}
    freqs = np.linspace(0.55, 0.62, 40)
    rtol = 1e-4 if backend == "gpu" else 1e-6
    for method in _methods(backend):
        for obj, want in ((data, _flat_chi2(*data[1:])),
                          (two, sum(_flat_chi2(*b[1:]) for b in two.values()))):
            res = bls(obj, freqs, method=method, backend=backend)
            assert res.chi2_flat == pytest.approx(want, rel=rtol), method
            np.testing.assert_allclose(res.delta_chi2, res.power * res.chi2_flat)


def test_reference_functions_fill_chi2_flat():
    data = _lc(np.random.default_rng(6), n=40)
    freqs = np.array([0.5, 0.588])
    for res in (mb.sparse_bls_reference(*data, freqs), mb.eebls_reference(*data, freqs)):
        assert res.chi2_flat == pytest.approx(_flat_chi2(*data[1:]))
    two = {"g": data, "r": data}
    for res in (mb.multiband_sparse_bls_reference(two, freqs),
                mb.multiband_eebls_reference(two, freqs)):
        assert res.chi2_flat == pytest.approx(2 * _flat_chi2(*data[1:]))


def test_from_rho_star_matches_the_duration_formula():
    prior = DensityPrior.from_rho_star(5.0)
    assert (prior.density_range, prior.duration_range) == ((5.0, 5.0), (0.3, 1.5))
    assert (prior.q_cap, prior.bins_per_qmin, prior.max_nbins) == (0.25, 3.0, 2048)
    f = np.array([1 / 15.0, 1.0, 1 / 0.3])
    q0 = 0.0756 * 5.0 ** (-1 / 3) * f ** (2 / 3)  # independent small-angle form
    q_lo, q_hi = density_duration_bounds(f, prior.density_range, prior.duration_range)
    np.testing.assert_allclose(q_lo, 0.3 * q0, rtol=0.02)  # arcsin vs small angle: 1.8% at 0.3 d
    np.testing.assert_allclose(q_hi, 1.5 * q0, rtol=0.02)
    spec = prior.spec(f, binned=True)
    np.testing.assert_array_equal(spec.nbins, np.clip(np.round(3.0 / q_lo), 50, 2048))
    assert DensityPrior.from_rho_star((0.6, 1.0)).density_range == (0.6, 1.0)
    res = bls(_lc(np.random.default_rng(7)), f, method="fast", backend="cpu",
              config=SearchConfig(density_prior=prior, sign="negative"))
    np.testing.assert_array_equal(res.nbins, spec.nbins)
