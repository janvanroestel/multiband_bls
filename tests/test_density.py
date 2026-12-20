"""Tests for the density-based search (period-dependent duration range)."""

from __future__ import annotations

import numpy as np
import pytest

from multiband_bls import (
    DensityPrior,
    SearchConfig,
    bls,
    density_duration_bounds,
    density_frequency_grid,
    gpu_available,
)
from multiband_bls._common import _log_widths
from multiband_bls.density import RHO_SUN, central_duration_fraction
from multiband_bls.engine import (
    BestFit,
    DurationSpec,
    Implementation,
    RunOutput,
    execute,
)

RHO = (0.2, 5.0)


def test_central_duration_matches_sun_earth():
    # Earth transit: ~13 h over 365.25 d -> q ~ 1.5e-3 (circular, central)
    q = float(central_duration_fraction(1.0 / 365.25, 1.0))
    assert q == pytest.approx(13.0 / 24.0 / 365.25, rel=0.05)
    assert float(central_duration_fraction(100.0, 1.0)) == pytest.approx(0.5)  # saturates


def test_bounds_scale_with_period_and_density():
    f = np.array([0.1, 1.0, 10.0])
    lo, hi = density_duration_bounds(f, RHO, (0.1, 1.5), q_cap=0.5)
    assert np.all(np.diff(lo) > 0) and np.all(np.diff(hi) > 0)  # shorter P -> larger q
    assert np.all(lo < hi)
    # P^(-2/3) law in the small-q regime
    assert hi[1] / hi[0] == pytest.approx(10 ** (2 / 3), rel=0.05)
    capped = density_duration_bounds(np.array([50.0]), RHO, q_cap=0.2)
    assert capped[1][0] == pytest.approx(0.2)


def test_bad_ranges_rejected():
    f = np.array([1.0])
    for bad in [(0.0, 1.0), (2.0, 1.0), (np.nan, 1.0)]:
        with pytest.raises(ValueError):
            density_duration_bounds(f, bad)
    with pytest.raises(ValueError):
        density_duration_bounds(f, RHO, (0.0, 1.0))
    with pytest.raises(ValueError):
        density_duration_bounds(f, RHO, q_cap=1.5)


def test_grid_is_sparser_than_uniform_and_resolves_narrowest_box():
    t = np.array([0.0, 365.25 * 3])
    grid = density_frequency_grid(t, 0.05, 5.0, RHO)
    assert grid[0] == pytest.approx(0.2) and grid[-1] <= 20.0
    assert np.all(np.diff(grid) > 0)
    q_lo, _ = density_duration_bounds(grid[:-1], RHO)
    step_limit = q_lo / (3.0 * (t[1] - t[0]))
    assert np.all(np.diff(grid) <= step_limit * 1.01)
    # a uniform grid sized for the smallest q_lo over the range needs far more points
    uniform_n = (20.0 - 0.2) / (q_lo.min() / (3.0 * (t[1] - t[0])))
    assert grid.size < uniform_n / 3


def _prior(**kw):
    return DensityPrior(RHO, **kw)


def test_spec_follows_the_physical_range_at_every_frequency():
    rng = np.random.default_rng(0)
    freqs = rng.permutation(np.geomspace(0.1, 20.0, 400))  # unsorted input
    spec = _prior().spec(freqs, binned=True)
    lo, hi = density_duration_bounds(freqs, RHO)
    # the range is the physical one, up to the widening that puts a whole bin inside it
    np.testing.assert_array_equal(spec.q_min[~spec.widened], lo[~spec.widened])
    np.testing.assert_array_equal(spec.q_max[~spec.widened], hi[~spec.widened])
    one_bin = 1.0 / spec.nbins
    assert np.all(spec.q_min >= lo - one_bin) and np.all(spec.q_max <= hi + one_bin)
    assert np.all(spec.kmi >= spec.q_min * spec.nbins - 1e-9)
    assert np.all(spec.kma <= spec.q_max * spec.nbins + 1e-9)
    # long periods get a narrower minimum width and so more bins
    assert np.all(np.diff(spec.nbins[np.argsort(freqs)]) <= 0)
    sparse = _prior().spec(freqs, binned=False)
    assert sparse.nbins is None
    np.testing.assert_array_equal(sparse.q_min, lo)


def test_unrepresentable_width_range_is_widened():
    # q ~ 0.0764 at 1/day with 65 bins: no integer width fits, so q_max moves up to one
    spec = DensityPrior((1.0, 1.0), (1.0, 1.0)).spec(np.array([1.0]), binned=True)
    assert spec.widened[0] and spec.q_max[0] > spec.q_min[0]
    assert spec.kmi[0] == spec.kma[0]


def test_duration_spec_rejects_what_the_cores_cannot_search():
    good = DurationSpec.fixed(3, 0.05, 0.1, 100)
    nb, kmi, kma = good.nbins, good.kmi, good.kma
    for bad in ((nb, kmi * 0, kma), (nb, kma + 1, kma), (nb, kmi, nb + 1),
                (nb * 2000, kmi, kma)):
        with pytest.raises(ValueError, match="DurationSpec"):
            DurationSpec(good.q_min, good.q_max, good.widened, *bad)
    with pytest.raises(ValueError, match="one entry per frequency"):
        DurationSpec(good.q_min, good.q_max[:2], good.widened)
    with pytest.raises(ValueError, match="max_nbins"):
        DensityPrior(RHO, max_nbins=200_000)


def test_width_table_is_log_widths_per_frequency():
    spec = _prior().spec(np.geomspace(0.1, 20.0, 300), binned=True)
    widths, offsets, profile = spec.width_table(0.3)
    for i in (0, 57, 150, 299):
        p = profile[i]
        np.testing.assert_array_equal(widths[offsets[p]:offsets[p + 1]],
                                      _log_widths(int(spec.kmi[i]), int(spec.kma[i]), 0.3))
    assert spec.width_table(0.3)[0] is widths  # built once


def test_default_bins_match_auto_nbins():
    freqs = np.geomspace(0.05, 20.0, 400)
    spec = _prior().spec(freqs, binned=True)
    want = np.clip(np.round(5.0 / density_duration_bounds(freqs, RHO)[0]), 50, 500)
    np.testing.assert_array_equal(spec.nbins, want)


def test_max_nbins_and_bins_per_qmin_set_the_bin_count():
    # white-dwarf host: rho ~ 3e5 solar, giant companion -> q ~ 4e-4 at 16 d
    prior = DensityPrior((2.9e5, 2.9e5), (2.0, 14.0), bins_per_qmin=3.0, max_nbins=8000)
    freqs = np.array([1.0 / 16.0, 1.0, 10.0])
    spec = prior.spec(freqs, binned=True)
    q_lo = prior.bounds(freqs)[0]
    np.testing.assert_array_equal(spec.nbins, np.clip(np.round(3.0 / q_lo), 50, 8000))
    assert spec.nbins.max() > 500
    for kw in ({"bins_per_qmin": 0.5}, {"bins_per_qmin": np.nan}, {"max_nbins": 10},
               {"max_nbins": 600.5}):
        with pytest.raises(ValueError):
            DensityPrior(RHO, **kw)


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy and a CUDA device")
def test_gpu_fast_with_thousands_of_bins_matches_cpu():
    rng = np.random.default_rng(11)
    period = 3.0
    t = _transit(period, 1.0, rng, n=1500)[0]
    q = 0.003  # a white-dwarf-like narrow eclipse
    y = 1.0 - 0.5 * (((t / period + 0.2) % 1.0) < q) + rng.normal(0.0, 0.02, t.size)
    prior = DensityPrior((2.9e5, 2.9e5), (2.0, 14.0), bins_per_qmin=3.0, max_nbins=6000)
    freqs = 1.0 / period + np.arange(-200, 201) * 1e-6
    cfg = SearchConfig(density_prior=prior, sign="negative")
    gpu = bls((t, y, np.full(t.size, 0.02)), freqs, method="fast", backend="gpu", config=cfg)
    cpu = bls((t, y, np.full(t.size, 0.02)), freqs, method="fast", backend="cpu", config=cfg)
    assert gpu.nbins.max() > 500
    assert gpu.best_period == pytest.approx(period, rel=1e-3)
    np.testing.assert_allclose(gpu.power, cpu.power, rtol=1e-3, atol=1e-4)


def test_config_exclusivity_and_defaults():
    with pytest.raises(ValueError, match="density_prior"):
        SearchConfig(q_min=0.01, density_prior=_prior())
    with pytest.raises(ValueError, match="density_prior"):
        SearchConfig(q_max=0.1, density_prior=_prior())
    assert SearchConfig().resolve_q("sparse") == (0.01, 0.15)
    assert SearchConfig().resolve_q("binned") == (0.01, 0.10)
    assert SearchConfig(q_min=0.02, q_max=0.2).resolve_q("fast") == (0.02, 0.2)


class _Fake(Implementation):
    """Stand-in backend recording what the executor asks of it."""

    method, backend, multiband, exact = "binned", "cpu", True, True

    def __init__(self, counts: list[bool], power=None) -> None:
        self.counts, self.calls, self.n = counts, [], 0
        self.power = power

    def check_frequencies(self, prep, freqs, opts):
        pass

    def run(self, prep, freqs, spec, opts):
        has = self.counts[min(self.n, len(self.counts) - 1)]
        self.n += 1
        self.calls.append((freqs.copy(), spec))
        p = freqs.copy() if self.power is None else self.power(freqs)
        k = np.full(freqs.size, 3, dtype=np.int64) if has else None
        best = float(p.max())
        return RunOutput(p, BestFit(float(freqs[int(np.argmax(p))]), 0.1, 0.01,
                                    np.array([0.1]), best), k)


def _prep(denom=1.0):
    from multiband_bls.engine import Prepared
    return Prepared(denom)


def test_executor_passes_n_bands_used_and_durations_through():
    f = np.array([20.0, 0.1])
    spec = _prior().spec(f, binned=True)
    from multiband_bls.engine import RunOptions
    res = execute(_Fake([False]), _prep(), f, spec, RunOptions())
    assert res.n_bands_used is None
    res = execute(_Fake([True]), _prep(), f, spec, RunOptions())
    np.testing.assert_array_equal(res.n_bands_used, [3, 3])
    assert res.method == "binned" and res.backend == "cpu"
    np.testing.assert_array_equal(res.nbins, spec.nbins)
    with pytest.raises(ValueError, match="one entry per frequency"):
        execute(_Fake([True]), _prep(), f[:1], spec, RunOptions())


def test_executor_no_detection_reports_callers_first_frequency():
    from multiband_bls.engine import RunOptions
    f = np.array([20.0, 2.0])
    spec = _prior().spec(f, binned=True)
    res = execute(_Fake([False], power=np.zeros_like), _prep(), f, spec, RunOptions())
    assert np.all(res.power == 0.0) and not res.has_solution
    assert res.best_frequency == 20.0 and res.best_period == pytest.approx(0.05)


def test_executor_orders_power_like_the_caller_and_keeps_best():
    from multiband_bls.engine import RunOptions
    f = np.array([5.0, 0.2, 1.0, 12.0])
    spec = _prior().spec(f, binned=True)
    res = execute(_Fake([False]), _prep(), f, spec, RunOptions())
    np.testing.assert_array_equal(res.power, f)  # power[i] belongs to frequency[i]
    assert res.best_frequency == 12.0 and res.has_solution


def test_executor_passes_frequencies_through_untouched():
    from multiband_bls.engine import RunOptions
    fake = _Fake([False])
    f = np.array([3.0, 1.0, 2.0])  # unsorted
    execute(fake, _prep(), f, DurationSpec.fixed(3, 0.01, 0.1, 100), RunOptions())
    np.testing.assert_array_equal(fake.calls[0][0], f)


def _transit(period, rho, rng, n=400, sigma=0.01, depth=0.05, baseline=60.0):
    t = np.sort(rng.uniform(0.0, baseline, n))
    q = float(central_duration_fraction(1.0 / period, rho))
    phase = ((t - 0.3) / period + 0.5) % 1.0 - 0.5
    y = 1.0 - depth * (np.abs(phase) < 0.5 * q) + rng.normal(0.0, sigma, n)
    return t, y, np.full(n, sigma), q


@pytest.mark.parametrize("period", [0.7, 1.9, 3.3])
def test_recovers_transit_with_density_grid(period):
    rng = np.random.default_rng(int(period * 10))
    t, y, dy, q = _transit(period, 1.0, rng)
    cfg = SearchConfig(density_prior=_prior())
    res = bls((t, y, dy), p_min=0.5, p_max=5.0, method="fast", backend="cpu", config=cfg)
    assert res.best_period == pytest.approx(period, rel=2e-3)
    assert res.best_duration == pytest.approx(q * period, rel=0.5)
    assert res.power.shape == res.frequency.shape
    assert np.unique(res.q_min).size > 1


def test_multiband_methods_recover_with_density_prior():
    rng = np.random.default_rng(3)
    bands = {}
    for b, depth in {"g": 0.05, "r": 0.03}.items():
        t, y, dy, _ = _transit(2.1, 1.0, rng, n=300, depth=depth)
        bands[b] = (t, y, dy)
    grid = density_frequency_grid(bands["g"][0], 1.0, 4.0, RHO)
    cfg = SearchConfig(density_prior=_prior())
    for method, stride in (("binned", 1), ("fast", 1), ("sparse", 16)):
        res = bls(bands, grid[::stride], method=method, backend="cpu", config=cfg)
        assert res.best_period == pytest.approx(2.1, rel=5e-3), method
        assert res.bands == ("g", "r")
        assert np.asarray(res.best_depth).shape == (2,)


def test_rho_sun_constant():
    assert pytest.approx(1.41) == RHO_SUN


def test_q_floor_clamps_lower_bound_and_coarsens_grid():
    f = np.array([0.01, 0.1, 1.0, 10.0])
    free_lo, _ = density_duration_bounds(f, RHO)
    lo, hi = density_duration_bounds(f, RHO, q_floor=0.01)
    assert np.all(lo >= 0.01) and np.all(hi >= lo)
    assert lo[0] == pytest.approx(0.01) and free_lo[0] < 0.01  # floor binds at long period
    assert np.allclose(lo[-1], free_lo[-1])                      # and not at short period
    prior = DensityPrior(RHO, q_floor=0.01)
    assert np.all(prior.bounds(f)[0] >= 0.01)
    t = np.linspace(0.0, 30.0, 200)
    assert prior.grid(t, 0.5, 100.0).size < DensityPrior(RHO).grid(t, 0.5, 100.0).size
    assert np.all(prior.spec(1.0 / np.geomspace(0.5, 100.0, 500), binned=False).q_min >= 0.01)
    for bad in (0.0, -1.0, 0.3):  # <= 0 or above q_cap (0.25)
        with pytest.raises(ValueError, match="q_floor"):
            DensityPrior(RHO, q_floor=bad)
        with pytest.raises(ValueError, match="q_floor"):
            density_duration_bounds(f, RHO, q_floor=bad)
    assert DensityPrior(RHO).q_floor is None


@pytest.mark.parametrize("method", ["binned", "fast", "sparse"])
def test_collapsed_range_at_cap_is_searchable_and_respects_cap(method):
    """q_floor == q_cap leaves a single allowed width: widening must stay <= q_cap and the
    sparse search (half-open [q_min, q_max)) must still admit windows."""
    prior = DensityPrior((0.2, 5.0), q_floor=0.25, q_cap=0.25)
    freqs = np.array([0.5, 1.0, 2.0])
    spec = prior.spec(freqs, binned=method != "sparse")
    assert np.all(spec.q_max <= 0.25 + 1e-12) and np.all(spec.q_min < spec.q_max)
    assert spec.widened.all()
    # quarter-period eclipse at P = 1 d, one band and two
    t = np.arange(0.0, 20.0, 0.01)
    y = np.where((t % 1.0) < 0.25, 1.0, 0.0)
    dy = np.ones_like(t)
    for data in ((t, y, dy), {"a": (t, y, dy), "b": (t + 0.005, y, dy)}):
        res = bls(data, freqs, method=method, backend="cpu",
                  config=SearchConfig(density_prior=prior, min_points=1))
        assert res.power[1] > 0.5 and res.best_period == pytest.approx(1.0)
        assert np.all(res.q_max <= 0.25 + 1e-12)
