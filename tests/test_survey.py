"""Survey-search features: delta chi^2, rho_star, per-frequency widths, plans, peaks, batch."""

from __future__ import annotations

import itertools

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


# --------------------------------------------------------------------------- #
# Plans, peaks, batch                                                          #
# --------------------------------------------------------------------------- #
PRIOR = DensityPrior.from_rho_star(1.0)
CFG = SearchConfig(density_prior=PRIOR, sign="negative")


def _plan(backend="cpu", baseline=60.0, **kw):
    return mb.bls_plan(baseline=baseline, p_min=0.5, p_max=5.0, config=CFG, backend=backend,
                       **kw)


def _stars(rng, n=3, multi=False):
    out = []
    for i in range(n):
        a = _lc(rng, n=300, period=1.1 + 0.7 * i, q=0.04, depth=0.04)
        out.append({"g": a, "r": _lc(rng, n=200, period=1.1 + 0.7 * i, q=0.04, depth=0.03)}
                   if multi else a)
    return out


def _brute_peaks(power, score, freqs, q_lo, baseline, top_k, sep, n_int):
    """Pure-Python reference of the peak selection."""
    log_f = np.log(freqs)
    width = (log_f[-1] - log_f[0]) / n_int
    interval = [0 if width == 0 else min(int((v - log_f[0]) / width), n_int - 1)
                for v in log_f]
    quota = [top_k // n_int + (1 if j < top_k % n_int else 0) for j in range(n_int)]
    alive = [bool(power[i] > 0 and np.isfinite(score[i])) for i in range(freqs.size)]
    picks = []
    while len(picks) < top_k:
        best = None
        for i in range(freqs.size):
            if alive[i] and quota[interval[i]] and (best is None or score[i] > score[best]):
                best = i
        if best is None:
            break
        picks.append(best)
        quota[interval[best]] -= 1
        alive[best] = False
        for j in range(freqs.size):
            if abs(freqs[j] - freqs[best]) < sep * max(q_lo[best], q_lo[j]) / baseline:
                alive[j] = False
    return picks


@pytest.mark.parametrize("xp_name", ["numpy", pytest.param("cupy", marks=GPU.marks)])
@pytest.mark.parametrize("top_k, sep, n_int", [(6, 3.0, 1), (7, 3.0, 3), (5, 0.0, 2),
                                               (40, 25.0, 4), (1, 1.0, 1)])
def test_select_peaks_matches_brute_force(xp_name, top_k, sep, n_int):
    from multiband_bls.peaks import select_peaks

    xp = pytest.importorskip(xp_name)
    rng = np.random.default_rng(top_k)
    freqs = np.geomspace(0.2, 3.0, 400)
    q_lo = 0.01 * freqs ** (2 / 3)
    power = np.round(rng.uniform(0, 1, (3, freqs.size)), 2)  # rounding makes ties
    power[0, ::3] = 0.0
    power[2] = 0.0  # no candidate at all
    baselines = np.array([60.0, 25.0, 40.0])
    got = select_peaks(xp, xp.asarray(power.copy()), xp.asarray(power), freqs, q_lo,
                       baselines, top_k, sep, n_int)
    got = got if xp is np else got.get()
    for s in range(3):
        want = _brute_peaks(power[s], power[s], freqs, q_lo, baselines[s], top_k, sep, n_int)
        assert list(got[s][got[s] >= 0]) == want


@pytest.mark.parametrize("xp_name", ["numpy", pytest.param("cupy", marks=GPU.marks)])
@pytest.mark.parametrize("nf, block", [(1000, 100), (1037, 100), (50, 100), (205, 100)])
def test_normalise_power_uses_local_median_and_mad(xp_name, nf, block):
    from multiband_bls.peaks import normalise_power

    xp = pytest.importorskip(xp_name)
    rng = np.random.default_rng(nf)
    d = rng.uniform(0, 4, (2, nf))
    got = normalise_power(xp, xp.asarray(d), block)
    got = got if xp is np else got.get()
    n_blocks = max(1, nf // block)
    edges = [i * block for i in range(n_blocks)] + [nf]
    for s in range(2):
        a = np.sqrt(d[s])
        parts = [a[i:j] for i, j in itertools.pairwise(edges)]
        centre = [0.5 * (i + j - 1) for i, j in itertools.pairwise(edges)]
        med = [np.median(p) for p in parts]
        mad = [np.median(np.abs(p - m)) for p, m in zip(parts, med, strict=True)]
        x = np.arange(nf)
        want = (a - np.interp(x, centre, med)) / (1.48 * np.interp(x, centre, mad))
        np.testing.assert_allclose(got[s], want, rtol=1e-12, atol=1e-12)
    assert np.all(np.asarray(normalise_power(np, np.full((1, 30), 2.0), 10)) == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("multi", [False, True])
def test_batch_matches_single_searches(backend, multi):
    stars = _stars(np.random.default_rng(8), multi=multi)
    plan = _plan(backend)
    out = mb.bls_batch(stars, plan, top_k=5, chunk_size=2, return_periodogram=True)
    for i, star in enumerate(stars):
        res = bls(star, plan=plan)
        direct = bls(star, plan.frequencies, method="fast", backend=backend, config=CFG)
        np.testing.assert_allclose(out.periodograms[i], res.power, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(res.power, direct.power, rtol=1e-4, atol=1e-6)
        assert out.chi2_flat[i] == pytest.approx(res.chi2_flat)
        # GPU float32 sums vary from run to run, so a tie between neighbouring grid points
        # can resolve differently: require the batch's pick to be as good as the best
        at_pick = res.power[np.searchsorted(res.frequency, out.frequency[i, 0])]
        assert at_pick == pytest.approx(res.best_power, rel=1e-4 if backend == "gpu" else 1e-12)
        assert out.power[i, 0] == pytest.approx(res.best_power, rel=1e-4)
        assert out.delta_chi2[i, 0] == pytest.approx(res.best_power * res.chi2_flat, rel=1e-4)
        assert out.period[i, 0] == pytest.approx(1.1 + 0.7 * i, rel=2e-3)
        assert out.duration[i, 0] == pytest.approx(out.q[i, 0] * out.period[i, 0])
        # the reported window reproduces the point count, depth and delta chi^2
        t = star["g"][0] if multi else star[0]
        y, dy = (star["g"] if multi else star)[1:]
        phase = ((t - out.t_ref[i]) * out.frequency[i, 0]) % 1.0
        bins = (phase * out.nbins[i, 0]).astype(int)
        inside = (bins - out.start_bin[i, 0]) % out.nbins[i, 0] < out.width_bins[i, 0]
        n_in = np.atleast_1d(out.n_in[i, 0])[0]
        assert n_in == inside.sum()
        w = 1 / dy ** 2
        depth = np.sum(w[inside] * y[inside]) / w[inside].sum() \
            - np.sum(w[~inside] * y[~inside]) / w[~inside].sum()
        assert np.atleast_1d(out.depth[i, 0])[0] == pytest.approx(depth, rel=1e-4)
        mid = (out.t0[i, 0] - 0.4) / (1.1 + 0.7 * i) % 1.0  # transit starts at 0.4
        # windows enclosing the same points tie: the epoch is only known to the window
        assert mid == pytest.approx(0.02, abs=0.5 * out.q[i, 0] + 0.005)
    assert out.bands == (("g", "r") if multi else None)
    assert out.depth.shape == ((3, 5, 2) if multi else (3, 5))
    assert np.all(out.n_peaks == 5)
    assert np.all(np.diff(out.score, axis=1) <= 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_normalised_rank_intervals_and_multiband_order(backend):
    stars = _stars(np.random.default_rng(9), multi=True)
    stars[1] = {"r": stars[1]["r"], "g": stars[1]["g"]}  # same labels, other order
    out = mb.bls_batch(stars, _plan(backend), top_k=6, n_intervals=3, rank="normalised",
                       rescale_errors=True)
    assert out.bands == ("g", "r") and out.periodograms is None
    edges = np.geomspace(1 / 5.0, 1 / 0.5, 4)
    for row in out.frequency:
        assert np.all(np.histogram(row, bins=edges * [1 - 1e-9, 1, 1, 1 + 1e-9])[0] == 2)


def test_batch_without_detections_and_empty():
    t = np.linspace(0.0, 30.0, 100)
    out = mb.bls_batch([(t, np.ones(100), np.ones(100))], _plan(), top_k=4)
    assert out.n_peaks[0] == 0 and np.all(np.isnan(out.frequency))
    assert np.all(out.start_bin == -1) and np.all(out.n_in == -1)
    empty = mb.bls_batch([], _plan())
    assert empty.frequency.shape == (0, 30) and empty.bands is None


@pytest.mark.parametrize("kw", [{"top_k": 0}, {"top_k": 2.0}, {"peak_sep": -1.0},
                                {"peak_sep": np.nan}, {"n_intervals": 31},
                                {"block_size": 1}, {"chunk_size": 0}, {"rank": "snr"}])
def test_batch_rejects_bad_options(kw):
    with pytest.raises(ValueError, match="bls_batch"):
        mb.bls_batch(_stars(np.random.default_rng(1), n=1), _plan(), **kw)


def test_batch_rejects_bad_stars_with_their_index():
    stars = _stars(np.random.default_rng(1), n=2)
    plan = _plan()
    t, y, dy = stars[1]
    with pytest.raises(ValueError, match=r"lightcurves\[1\].*baseline"):
        mb.bls_batch([stars[0], (2 * t, y, dy)], plan)
    with pytest.raises(ValueError, match=r"lightcurves\[1\].*baseline"):
        mb.bls_batch([stars[0], (np.ones_like(t), y, dy)], plan)
    with pytest.raises(ValueError, match=r"lightcurves\[1\].*non-finite"):
        mb.bls_batch([stars[0], (t, y * np.nan, dy)], plan)
    with pytest.raises(ValueError, match="all light curves"):
        mb.bls_batch([stars[0], {"g": stars[1]}], plan)
    with pytest.raises(ValueError, match="rescale_errors"):
        mb.bls_batch(stars, plan, rescale_errors=True)


def test_plan_is_isolated_and_rejects_conflicting_arguments():
    stars = _stars(np.random.default_rng(2), n=1)
    freqs = np.linspace(0.3, 1.5, 3000)
    plan = mb.bls_plan(baseline=60.0, frequencies=freqs, config=CFG)
    first = bls(stars[0], plan=plan)
    freqs *= 2.0                # neither the caller's grid ...
    first.frequency[:] = 1.0    # ... nor a result can change the plan
    first.q_min[:] = 0.2
    again = bls(stars[0], plan=plan)
    np.testing.assert_array_equal(again.power, first.power)
    assert again.frequency[0] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        plan.frequencies[0] = 1.0
    for kw in ({"frequencies": freqs}, {"p_min": 1.0}, {"config": CFG}, {"method": "binned"},
               {"backend": "gpu"}, {"coarse_factor": 2}, {"dlogq": 0.1}, {"n_refine": 3},
               {"oversample": 3.0}):
        with pytest.raises(ValueError, match="plan"):
            bls(stars[0], plan=plan, **kw)
    snap = mb.bls_prepare(stars[0], method="fast")
    np.testing.assert_array_equal(bls(snap, plan=plan).power, again.power)
    with pytest.raises(ValueError, match="prepared"):
        bls(mb.bls_prepare(stars[0]), plan=plan)
    for bad in ({"baseline": 0.0, "p_min": 1.0, "p_max": 2.0}, {"baseline": 60.0},
                {"baseline": 60.0, "frequencies": freqs[::-1]},
                {"baseline": 60.0, "frequencies": freqs, "p_min": 1.0},
                {"baseline": 60.0, "frequencies": freqs, "backend": "auto"}):
        with pytest.raises(ValueError):
            mb.bls_plan(**bad)
    fixed = mb.bls_plan(baseline=60.0, p_min=0.5, p_max=2.0)
    assert np.all(fixed.spec.q_min == 0.01) and np.unique(fixed.spec.nbins).size == 1


def test_group_by_density_covers_every_star():
    rho = np.array([1.0, 1.05, 5.0, 0.3, 1.3, 0.31])
    groups = mb.group_by_density(rho, step=1.1)
    assert sorted(np.concatenate([g[2] for g in groups]).tolist()) == list(range(6))
    for lo, hi, idx in groups:
        assert lo == rho[idx].min() and hi == rho[idx].max() and hi / lo < 1.1
    assert mb.group_by_density(np.array([])) == []
    for bad in (np.array([1.0, -1.0]), np.ones((2, 2))):
        with pytest.raises(ValueError):
            mb.group_by_density(bad)
    with pytest.raises(ValueError):
        mb.group_by_density(rho, step=1.0)


# --------------------------------------------------------------------------- #
# The requester's tests                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backend", BACKENDS)
def test_brightening_scores_at_noise_level(backend):
    rng = np.random.default_rng(20)
    t, y, dy = _lc(rng, depth=0.0)
    box = (((t - 0.4) / 1.7) % 1.0 < 0.05) * 0.06
    plan = _plan(backend)
    noise = bls((t, y, dy), plan=plan).power.max()
    assert bls((t, y - box, dy), plan=plan).power.max() > 3 * noise
    assert bls((t, y + box, dy), plan=plan).power.max() < 1.3 * noise


@pytest.mark.parametrize("backend", BACKENDS)
def test_min_points_counts_points_not_weight(backend):
    rng = np.random.default_rng(21)
    t, y, dy = _lc(rng, depth=0.0)
    y[100], dy[100] = y[100] - 5.0, 1e-5  # one very heavy, very deep point
    freqs = np.linspace(0.3, 1.5, 200)
    for n_min, found in ((1, True), (40, False)):
        res = bls((t, y, dy), freqs, method="fast", backend=backend,
                  config=SearchConfig(q_min=0.02, q_max=0.05, min_points=n_min,
                                      sign="negative"))
        assert bool(res.power.max() > 0.5) is found


def _reference_statistic(t, y, dy, f, nb, widths, min_points=3):
    """Dimming-only fast statistic at one frequency, from scratch."""
    w = 1 / dy ** 2
    w_hat = w / w.sum()
    x = y - np.sum(w_hat * y)
    b = np.minimum((((t - np.median(t)) * f % 1.0) * nb).astype(int), nb - 1)
    best = 0.0
    for width in widths:
        for start in range(nb):
            m = (b - start) % nb < width
            r, s = w_hat[m].sum(), np.sum(w_hat[m] * x[m])
            if min_points <= m.sum() < t.size and s <= 0 and 0 < r < 1:
                best = max(best, s * s / (r * (1 - r)))
    return best / np.sum(w_hat * x * x)


@pytest.mark.parametrize("backend", BACKENDS)
def test_density_search_equals_reference_at_every_frequency(backend):
    from multiband_bls._common import _log_widths

    rng = np.random.default_rng(22)
    t, y, dy = _lc(rng, n=80)
    freqs = np.array([1 / 15.0, 0.31, 1 / 1.7, 2.2, 1 / 0.3])
    res = bls((t, y, dy), freqs, method="fast", backend=backend, config=CFG)
    for i, f in enumerate(freqs):
        q_lo, q_hi = (float(q) for q in PRIOR.bounds(f))
        nb = int(np.clip(round(3 / q_lo), 50, 2048))
        kmi = max(1, int(np.ceil(q_lo * nb - 1e-9)))
        kma = max(kmi, int(np.floor(q_hi * nb + 1e-9)))
        want = _reference_statistic(t, y, dy, f, nb, _log_widths(kmi, kma, 0.3))
        assert res.nbins[i] == nb
        assert res.power[i] == pytest.approx(want, rel=1e-4, abs=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rho", [0.6, 1.0, 5.0])
@pytest.mark.parametrize("period, eta", [(0.3, 1.0), (1.0, 1.0), (5.0, 1.0), (15.0, 1.0),
                                         (1.0, 0.4)])  # eta 0.4: grazing
def test_injected_transits_are_recovered(backend, rho, period, eta):
    from multiband_bls.density import central_duration_fraction

    if backend == "cpu" and rho != 1.0:
        pytest.skip("one density is enough on the CPU (slow)")
    rng = np.random.default_rng(int(100 * period + 10 * rho))
    q = eta * float(central_duration_fraction(1.0 / period, rho))
    t = np.sort(rng.uniform(0.0, 400.0, 1500))
    y = 1.0 + rng.normal(0.0, 0.005, t.size) - 0.02 * (((t - 0.21) / period) % 1.0 < q)
    plan = mb.bls_plan(baseline=400.0, p_min=0.25, p_max=16.0, backend=backend,
                       config=SearchConfig(density_prior=DensityPrior.from_rho_star(rho),
                                           sign="negative"))
    out = mb.bls_batch([(t, y, np.full(t.size, 0.005))], plan, top_k=5)
    assert out.period[0, 0] == pytest.approx(period, rel=1e-3)


@pytest.mark.parametrize("backend", [GPU])
def test_float_float_folding_gives_the_float64_peaks(backend):
    rng = np.random.default_rng(23)
    t = np.sort(rng.uniform(0.0, 2000.0, 600)) + 2458000.0  # ~7000 cycles at 0.3 d
    y = 1.0 + rng.normal(0.0, 0.01, t.size) - 0.04 * ((t / 0.3) % 1.0 < 0.08)
    lc = (t, y, np.full(t.size, 0.01))
    freqs = 1 / 0.3 + np.linspace(-0.01, 0.01, 4000)
    out = {b: mb.bls_batch([lc], mb.bls_plan(baseline=2000.0, frequencies=freqs, config=CFG,
                                             backend=b), top_k=5) for b in ("cpu", backend)}
    np.testing.assert_allclose(out["gpu"].frequency, out["cpu"].frequency)
    np.testing.assert_allclose(out["gpu"].delta_chi2, out["cpu"].delta_chi2, rtol=1e-3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["binned", "fast"])
@pytest.mark.parametrize("multi", [False, True])
def test_each_frequency_alone_equals_the_whole_grid(backend, method, multi):
    """Per-frequency durations: no frequency depends on its neighbours (any order)."""
    data = _stars(np.random.default_rng(30), n=1, multi=multi)[0]
    freqs = np.array([2.9, 0.21, 0.6, 0.6, 1.7, 0.33, 3.1, 0.9])  # unsorted, one repeat
    kw = {"method": method, "backend": backend, "config": CFG, "compute_n_bands_used": False}
    whole = bls(data, freqs, **kw)
    alone = [bls(data, np.array([f]), **kw) for f in freqs]
    np.testing.assert_allclose(whole.power, [r.power[0] for r in alone], rtol=1e-5, atol=1e-7)
    assert list(whole.nbins) == [r.nbins[0] for r in alone]
    assert np.unique(whole.nbins).size > 3
    if backend == "cpu" and method == "fast":
        threaded = bls(data, freqs, n_threads=4, **kw)
        np.testing.assert_array_equal(threaded.power, whole.power)


# --------------------------------------------------------------------------- #
# Regressions from the inspection                                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("method", ["sparse", "binned", "fast"])
def test_arbitrary_durations_are_independent_per_frequency(method, multi, backend):
    """All ten implementations, random nbins/kmi/kma (or q range) per frequency."""
    from multiband_bls.backends import get_implementation
    from multiband_bls.engine import DurationSpec, RunOptions

    if method == "sparse" and backend == "gpu":
        pytest.skip("there is no GPU sparse search")
    rng = np.random.default_rng(31)
    data = _stars(rng, n=1, multi=multi)[0]
    freqs = rng.uniform(0.2, 3.0, 9)
    freqs[4] = freqs[1]
    q_min = rng.uniform(0.01, 0.05, 9)
    spec = DurationSpec(q_min, q_min * rng.uniform(1.5, 4.0, 9), np.zeros(9, dtype=bool))
    if method != "sparse":
        nb = rng.integers(40, 400, 9).astype(np.int32)
        kmi = (1 + rng.integers(0, 5, 9)).astype(np.int32)
        kma = (kmi + rng.integers(0, 30, 9)).astype(np.int32)
        spec = DurationSpec(kmi / nb, kma / nb, spec.widened, nb, kmi, kma)
    impl = get_implementation(method, backend, multi)
    prep = impl.prepare(data, False)
    opts = RunOptions(sign=-1.0, sign_name="negative", compute_n_bands_used=False)
    whole = impl.run(prep, freqs, spec, opts).power
    alone = [impl.run(prep, freqs[i:i + 1], spec.take([i]), opts).power[0] for i in range(9)]
    np.testing.assert_allclose(whole, alone, rtol=1e-5)
    assert np.all(whole > 0)
    if method != "sparse":
        coarse = impl.run(prep, freqs, spec,
                          RunOptions(sign=-1.0, sign_name="negative", coarse_factor=3,
                                     n_refine=1, compute_n_bands_used=False))
        done = slice(None) if coarse.evaluated is None else coarse.evaluated
        np.testing.assert_allclose(coarse.power[done], whole[done], rtol=1e-5)


@pytest.mark.parametrize("floor, cap, upward", [(None, 0.25, False), (0.02, 0.25, True),
                                                (0.02, 0.02, False)])
def test_collapsed_sparse_range_opens_downward_unless_floored(floor, cap, upward):
    prior = DensityPrior((1.0, 1.0), duration_range=(1.0, 1.0), q_cap=cap, q_floor=floor)
    f = np.array([1e-4 if floor else 0.05])
    q = prior.bounds(f)[0]
    spec = prior.spec(f, binned=False)
    assert spec.widened[0]
    assert (spec.q_max[0] > q[0]) is np.True_ if upward else spec.q_max[0] == q[0]
    assert spec.q_max[0] / spec.q_min[0] == pytest.approx(1.05)


def test_width_tables_are_read_only_and_nbins_is_checked_before_narrowing():
    from multiband_bls.engine import DurationSpec

    plan = _plan()
    for table in plan.spec.width_table(plan.dlogq):
        with pytest.raises(ValueError):
            table[0] = 10**6
    for bad in (2**32 + 100, 0, 1.5):
        with pytest.raises(ValueError, match="nbins"):
            DurationSpec.fixed(3, 0.01, 0.1, bad)
        with pytest.raises(ValueError):
            PRIOR.spec(np.array([1.0]), binned=True, nbins=bad)
    for bad in (100.5, True):  # would be representable after truncation
        with pytest.raises(ValueError, match="nbins"):
            PRIOR.spec(np.array([1.0]), binned=True, nbins=bad)


@pytest.mark.parametrize("xp_name", ["numpy", pytest.param("cupy", marks=GPU.marks)])
@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_non_finite_power_is_never_a_peak(xp_name, value):
    from multiband_bls.peaks import select_peaks

    xp = pytest.importorskip(xp_name)
    freqs = np.linspace(0.5, 1.0, 20)
    power = np.full((1, 20), 0.1)
    power[0, 7] = value
    got = select_peaks(xp, xp.zeros((1, 20)), xp.asarray(power), freqs, np.full(20, 0.01),
                       np.array([10.0]), 20, 0.0, 1)
    got = got if xp is np else got.get()
    assert 7 not in got[0] and (got[0] >= 0).sum() == 19


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_names_the_star_that_fails_late(backend, monkeypatch):
    from multiband_bls.backends import get_implementation
    from multiband_bls.engine import CapabilityError

    stars = _stars(np.random.default_rng(1), n=2)
    plan = _plan(backend)
    with pytest.raises(TypeError, match=r"lightcurves\[1\]"):
        mb.bls_batch([stars[0], None], plan)
    impl = type(get_implementation("fast", backend, False))

    def fail(*args, **kwargs):
        raise CapabilityError("no shared memory")

    monkeypatch.setattr(impl, "windows", fail)
    with pytest.raises(CapabilityError, match=r"lightcurves\[0\].*shared memory"):
        mb.bls_batch(stars, plan)


@pytest.mark.parametrize("backend", [GPU])
def test_batch_halves_the_chunk_when_the_device_runs_out_of_memory(backend, monkeypatch):
    import cupy as cp

    import multiband_bls.batch as batch

    stars = _stars(np.random.default_rng(1), n=3)
    plan = _plan(backend)
    want = mb.bls_batch(stars, plan, top_k=3)
    real = batch.select_peaks

    def small_device(xp, score, *args):
        if score.shape[0] > 1:
            raise cp.cuda.memory.OutOfMemoryError(1, 1)
        return real(xp, score, *args)

    monkeypatch.setattr(batch, "select_peaks", small_device)
    got = mb.bls_batch(stars, plan, top_k=3)
    # best peak only: a tied first pick can move by a grid step between GPU runs, which
    # shifts its exclusion zone and so which lower-ranked peaks survive
    np.testing.assert_allclose(got.delta_chi2[:, 0], want.delta_chi2[:, 0], rtol=1e-4)
    assert np.all(got.n_peaks == 3)


def test_plan_dlogq_and_private_state():
    stars = _stars(np.random.default_rng(3), n=1)
    plan = mb.bls_plan(baseline=60.0, p_min=0.5, p_max=2.0, dlogq=0.1)
    bls(stars[0], plan=plan, dlogq=0.1)
    with pytest.raises(ValueError, match="dlogq"):
        bls(stars[0], plan=plan, dlogq=0.3)
    assert not hasattr(plan.spec, "cache") and not hasattr(plan, "device_frequencies")


def test_group_by_density_extreme_range_and_infinite_step():
    groups = mb.group_by_density(np.array([1e-300, 1e300, 1.0]))
    assert [g[2].tolist() for g in groups] == [[0], [2], [1]]
    with pytest.raises(ValueError):
        mb.group_by_density(np.array([1.0]), step=np.inf)


def test_chunk_sizing_uses_the_shortest_light_curve():
    from multiband_bls.batch import _shortest_baseline

    t = np.linspace(0.0, 2.0, 10)
    stars = [(t, t, t), (10 * t, t, t), None, {"g": (t / 4, t, t), "r": (t / 2, t, t)}]
    assert _shortest_baseline(stars, _plan()) == pytest.approx(1.0)
