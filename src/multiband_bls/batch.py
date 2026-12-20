"""Fast BLS of many light curves with one :class:`~multiband_bls.plan.SearchPlan`."""

from __future__ import annotations

__all__ = ["BatchResult", "bls_batch", "group_by_density"]

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .backends import get_implementation
from .peaks import normalise_power, select_peaks
from .plan import SearchPlan

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_RANKS = ("delta_chi2", "normalised")
#: peak device bytes per frequency and star of a batch, per ranking
_BYTES_PER_FREQ = {"delta_chi2": 40, "normalised": 100}


def _host(a: Any) -> Any:
    return a.get() if hasattr(a, "get") else a


@contextmanager
def _for_star(index: int) -> Iterator[None]:
    """Name the light curve in any input or capability error raised for it."""
    try:
        yield
    except (ValueError, TypeError, KeyError) as exc:  # CapabilityError is a ValueError
        kind = ValueError if isinstance(exc, KeyError) else type(exc)
        raise kind(f"lightcurves[{index}]: {exc}") from exc


@dataclass(frozen=True)
class BatchResult:
    """Top-K peaks of every light curve of a batch.

    Peak arrays are ``(n_stars, top_k)``, best first; unused slots (``k >= n_peaks[star]``)
    hold NaN or -1. ``depth`` and ``n_in`` gain a last axis over ``bands`` for multiband
    data. ``power``, ``delta_chi2`` and the window (``start_bin``, ``width_bins``,
    ``n_in``, ``depth``) of a peak come from one evaluation at its frequency; ``score`` is
    the value the peaks were ranked by.

    ``start_bin`` of ``nbins`` is in the phase ``((t - t_ref[star]) * frequency) % 1``.
    ``t0`` is the mid-transit epoch on the caller's time axis, in ``[0, period)``.
    """

    frequency: Array
    period: Array
    power: Array
    delta_chi2: Array
    score: Array
    t0: Array
    duration: Array
    q: Array
    start_bin: IntArray
    width_bins: IntArray
    nbins: IntArray
    n_in: IntArray
    depth: Array
    n_peaks: IntArray
    chi2_flat: Array
    t_ref: Array
    bands: tuple[str, ...] | None
    frequencies: Array
    periodograms: Array | None = None  # (n_stars, nf) power, if requested


def group_by_density(
    rho_star: Array, step: float = 1.1
) -> list[tuple[float, float, IntArray]]:
    """Group stars whose densities differ by less than a factor ``step``.

    Returns ``(rho_lo, rho_hi, indices)`` per group, with ``rho_lo``/``rho_hi`` the extreme
    densities of its members: ``DensityPrior.from_rho_star((rho_lo, rho_hi))`` then covers
    every star of the group, so one plan serves them all.
    """
    rho = np.asarray(rho_star, dtype=np.float64)
    if rho.ndim != 1 or not np.all(np.isfinite(rho) & (rho > 0.0)):
        raise ValueError("rho_star must be a 1-D array of finite positive densities.")
    if not (np.isfinite(step) and step > 1.0):
        raise ValueError(f"step must be finite and > 1, got {step!r}.")
    if rho.size == 0:
        return []
    key = np.floor((np.log(rho) - np.log(rho.min())) / np.log(step))  # kept as float
    out = []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        out.append((float(rho[idx].min()), float(rho[idx].max()), idx))
    return out


def _check_options(top_k: int, peak_sep: float, n_intervals: int, rank: str,
                   block_size: int, chunk_size: int) -> None:
    for name, value, low in (("top_k", top_k, 1), ("n_intervals", n_intervals, 1),
                             ("block_size", block_size, 2), ("chunk_size", chunk_size, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
            raise ValueError(f"bls_batch: {name} must be an integer >= {low}, got {value!r}.")
    if n_intervals > top_k:
        raise ValueError("bls_batch: n_intervals must not exceed top_k.")
    if not (np.isfinite(peak_sep) and peak_sep >= 0.0):
        raise ValueError(f"bls_batch: peak_sep must be finite and >= 0, got {peak_sep!r}.")
    if rank not in _RANKS:
        raise ValueError(f"bls_batch: rank must be one of {_RANKS}, got {rank!r}.")


def _shortest_baseline(stars: Sequence[Any], plan: SearchPlan) -> float:
    """The shortest usable baseline of the batch (bad light curves are reported later)."""
    shortest = plan.baseline
    for data in stars:
        try:
            bands = data.values() if isinstance(data, Mapping) else [data]
            t = np.concatenate([np.asarray(b[0], dtype=np.float64) for b in bands])
            span = float(np.ptp(t))
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        if 0.0 < span < shortest:
            shortest = span
    return shortest


def _band_labels(lightcurves: Sequence[Any]) -> tuple[str, ...] | None:
    """The common band labels (``None``: single band); raise on a mixture."""
    first = lightcurves[0]
    labels = tuple(first) if isinstance(first, Mapping) else None
    for i, lc in enumerate(lightcurves):
        ok = (not isinstance(lc, Mapping) if labels is None
              else isinstance(lc, Mapping) and set(lc) == set(labels))
        if not ok:
            raise ValueError(
                f"lightcurves[{i}]: all light curves must be single-band (t, y, dy), or all "
                f"mappings with the same band labels as lightcurves[0].")
    return labels


def bls_batch(
    lightcurves: Sequence[Any],
    plan: SearchPlan,
    *,
    top_k: int = 30,
    peak_sep: float = 3.0,
    n_intervals: int = 1,
    rank: str = "delta_chi2",
    block_size: int = 2000,
    rescale_errors: bool = False,
    chunk_size: int = 64,
    return_periodogram: bool = False,
) -> BatchResult:
    """Search every light curve with ``plan`` and return its ``top_k`` peaks.

    Parameters
    ----------
    lightcurves :
        ``(t, y, dy)`` tuples, or band mappings with the same labels throughout.
    plan :
        From :func:`multiband_bls.bls_plan`; its ``backend`` is used.
    top_k, peak_sep, n_intervals :
        Keep up to ``top_k`` peaks, separated in frequency by at least
        ``peak_sep * q_lo / T`` (the larger ``q_lo`` of the two, ``T`` the star's
        baseline), shared evenly over ``n_intervals`` intervals equal in log period so that
        short periods cannot take every slot.
    rank :
        ``"delta_chi2"``, or ``"normalised"``: ``(sqrt(delta_chi2) - median) / (1.48 MAD)``
        with median and MAD in blocks of ``block_size`` frequencies.
    chunk_size :
        Stars held on the device at once (fewer if they would take more than a quarter of
        the free GPU memory, which leaves room for other processes).
    return_periodogram :
        Also return every star's full periodogram.
    """
    _check_options(top_k, peak_sep, n_intervals, rank, block_size, chunk_size)
    stars = list(lightcurves)
    freqs = plan.frequencies.copy()
    n_stars, nf = len(stars), freqs.size
    labels = _band_labels(stars) if stars else None
    if rescale_errors and labels is None and stars:
        raise ValueError("rescale_errors applies to multiband data (a mapping of bands) only.")
    impl: Any = get_implementation("fast", plan.backend, labels is not None)
    opts = plan.options(compute_n_bands_used=False)
    xp: Any = np
    f_d: Any = None
    out_of_memory: tuple[type[BaseException], ...] = ()
    chunk = int(chunk_size)
    if plan.backend == "gpu" and stars:
        import cupy

        xp = cupy
        f_d = plan._device_frequencies()
        out_of_memory = (cupy.cuda.memory.OutOfMemoryError,)
        pool = cupy.get_default_memory_pool()
        free = cupy.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
        # per star: the periodogram arrays and the ranking temporaries (measured), and the
        # suppression window of the peak selection
        reach = peak_sep * float(plan.spec.q_min.max()) / _shortest_baseline(stars, plan)
        window = np.searchsorted(freqs, freqs + 2.0 * reach, side="right") - np.arange(nf)
        per_star = _BYTES_PER_FREQ[rank] * nf + 48 * int(window.max())
        chunk = min(chunk, max(1, int(0.25 * free // per_star)))

    n_band = 1 if labels is None else len(labels)
    shape = (n_stars, top_k)
    floats = {k: np.full(shape, np.nan) for k in
              ("frequency", "period", "power", "delta_chi2", "score", "t0", "duration", "q")}
    ints = {k: np.full(shape, -1, dtype=np.int64) for k in ("start_bin", "width_bins", "nbins")}
    n_in = np.full((*shape, n_band), -1, dtype=np.int64)
    depth = np.full((*shape, n_band), np.nan)
    n_peaks = np.zeros(n_stars, dtype=np.int64)
    chi2_flat, t_ref = np.zeros(n_stars), np.zeros(n_stars)
    periodograms = np.zeros((n_stars, nf)) if return_periodogram else None
    q_lo, nbins = plan.spec.q_min, plan.spec.nbins
    assert nbins is not None

    def search_chunk(rows: range) -> None:
        preps, baselines = [], np.zeros(len(rows))
        for j, i in enumerate(rows):
            with _for_star(i):
                data = stars[i]
                if labels is not None:
                    data = {k: data[k] for k in labels}
                prep = impl.prepare(data, rescale_errors)
                t = (data[0] if labels is None
                     else np.concatenate([np.asarray(b[0], float) for b in data.values()]))
                baselines[j] = plan.check_baseline(t)
                impl.check_frequencies(prep, freqs, opts)
            preps.append(prep)

        raw = xp.empty((len(rows), nf))
        for j, (i, prep) in enumerate(zip(rows, preps, strict=True)):
            with _for_star(i):
                if plan.backend == "gpu":
                    impl.launch(prep, f_d, plan.spec, opts, raw[j])
                else:
                    raw[j] = impl.run(prep, freqs, plan.spec, opts).power
        denom = xp.asarray([p.denom if p.denom > 0.0 else np.inf for p in preps])
        raw /= denom[:, None]
        power = raw
        chi2 = np.array([p.chi2_flat for p in preps])
        delta = power * xp.asarray(chi2)[:, None]
        if periodograms is not None:
            periodograms[rows.start:rows.stop] = _host(power)
        score = delta if rank == "delta_chi2" else normalise_power(xp, delta, block_size)
        picks_x = select_peaks(xp, score, power, freqs, q_lo, baselines, top_k, peak_sep,
                               n_intervals)
        values = xp.take_along_axis(score, xp.maximum(picks_x, 0), axis=1)
        picks, values = _host(picks_x), _host(values)  # one transfer for the chunk

        found, second = [], []  # second pass: queued for every star, fetched once
        for j, (i, prep) in enumerate(zip(rows, preps, strict=True)):
            chi2_flat[i], t_ref[i] = prep.chi2_flat, prep.t_offset
            idx = picks[j][picks[j] >= 0]
            n_peaks[i] = idx.size
            if idx.size:
                floats["score"][i, : idx.size] = values[j][: idx.size]
                found.append((i, prep, idx))
                with _for_star(i):
                    second.append(impl.windows(prep, freqs[idx], plan.spec.take(idx), opts))
        if not found:
            return
        joined = [_host(xp.concatenate([w[a] for w in second])) for a in range(4)]
        ends = np.cumsum([idx.size for _, _, idx in found])[:-1]
        parts = [np.split(a, ends) for a in joined]

        for (i, prep, idx), sr2, first, width, sums in zip(found, *parts, strict=True):
            m = idx.size
            f = freqs[idx]
            nb = np.asarray(nbins[idx], dtype=np.int64)
            p = sr2 / prep.denom
            floats["frequency"][i, :m] = f
            floats["period"][i, :m] = 1.0 / f
            floats["power"][i, :m] = p
            floats["delta_chi2"][i, :m] = p * prep.chi2_flat
            ok = first >= 0
            q = width / nb
            phase = ((first + 0.5 * width) / nb) % 1.0
            floats["q"][i, :m] = np.where(ok, q, np.nan)
            floats["duration"][i, :m] = np.where(ok, q / f, np.nan)
            floats["t0"][i, :m] = np.where(ok, (phase / f + prep.t_offset) % (1.0 / f), np.nan)
            ints["start_bin"][i, :m] = first
            ints["width_bins"][i, :m] = np.where(ok, width, -1)
            ints["nbins"][i, :m] = nb
            sums = sums.astype(np.float64)
            count, s, r = sums[:, :, 0], sums[:, :, 1], sums[:, :, 2]
            d = r * (1.0 - r)
            measured = (ok[:, None] & (count >= 0.5) & (count < prep.band_n - 0.5)
                        & (d > 0.0) & (opts.sign * s >= 0.0))
            n_in[i, :m] = np.where(ok[:, None], np.rint(count), -1)
            depth[i, :m] = np.where(measured, s / np.where(measured, d, 1.0), np.nan) \
                * prep.flux_scale

    start = 0
    while start < n_stars:
        rows = range(start, min(start + chunk, n_stars))
        try:
            search_chunk(rows)
        except out_of_memory:
            if len(rows) == 1:
                raise
            chunk = len(rows) // 2
        else:
            start = rows.stop
            continue
        xp.get_default_memory_pool().free_all_blocks()  # after the traceback let go

    single = labels is None
    return BatchResult(
        frequency=floats["frequency"], period=floats["period"], power=floats["power"],
        delta_chi2=floats["delta_chi2"], score=floats["score"], t0=floats["t0"],
        duration=floats["duration"], q=floats["q"], start_bin=ints["start_bin"],
        width_bins=ints["width_bins"], nbins=ints["nbins"],
        n_in=n_in[..., 0] if single else n_in,
        depth=depth[..., 0] if single else depth,
        n_peaks=n_peaks, chi2_flat=chi2_flat, t_ref=t_ref, bands=labels,
        frequencies=freqs, periodograms=periodograms)
