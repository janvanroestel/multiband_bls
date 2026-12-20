"""Result containers for the (multiband) BLS periodograms."""

from __future__ import annotations

__all__ = ["BLSResult", "SearchOptions"]

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SearchOptions:
    """The resolved options a result was computed with (for reproducing the search)."""

    sign: str = "both"
    min_points: int = 3
    dlogq: float | None = None  # "fast" method only
    coarse_factor: int = 1
    n_refine: int = 20
    rescale_errors: bool = False
    requested_backend: str | None = None  # what the caller asked for ("auto", "gpu", ...)
    fallback: str | None = None  # why "auto" used the CPU instead of the GPU, if it did


@dataclass(frozen=True)
class BLSResult:
    """Outcome of a Sparse BLS search.

    Attributes
    ----------
    frequency:
        Trial frequencies that were scanned (1/day).
    power:
        ``Delta chi^2 / chi^2_flat`` at each trial frequency -- the fraction of
        variance explained by the best box, in ``[0, 1]``, maximised at the best
        period (the cuvarbase BLS convention). For the multiband search the bands
        are combined with matched-filter weighting before the ratio is taken.
    best_frequency, best_period:
        Frequency/period of the global ``power`` maximum.
    best_t0:
        Epoch of mid-transit (days), in ``[0, best_period)``.
    best_duration:
        Transit/eclipse duration (days) at the best solution.
    best_depth:
        Fitted depth. A scalar for single-band searches; one value per band for
        the multiband search (same order as :attr:`bands`). NaN for a band with
        no in-transit (or no out-of-transit) data at the best solution, i.e. a
        band whose depth was not measured.
    best_power:
        ``power`` at the best solution. 0 when no box passed the cuts at any
        frequency; the ``best_*`` fields then refer to the first trial
        frequency and should not be used.
    bands:
        Band labels for a multiband result, else ``None``.
    n_bands_used:
        Multiband results (else ``None``; also ``None`` from
        :func:`multiband_eebls_gpu_fast` with ``compute_n_bands_used=False``): for each trial
        frequency, the number of bands ``k`` contributing to that frequency's
        best window, or 0 if no window was selected there. For a fixed window
        and correct uncertainties each contributing band adds ~1 to
        ``Delta chi^2`` under pure noise, so the noise level of ``power`` grows
        with ``k`` and values at frequencies with different ``k`` are not
        directly comparable. (``power`` is maximised over windows, so this does
        not give a significance.)
    band_chi2_red:
        Multiband results only (else ``None``): per-band flat-model reduced
        chi^2, ``sum_i (x_tilde/sigma)^2 / (N_b - 1)``, from the *input* ``dy``
        (NaN for a single-point band). Values far from 1, or very different
        between bands, can mean the reported uncertainties are mis-scaled and the
        matched-filter band weights are off; see the ``rescale_errors`` option.
        But the flat-model chi^2 includes any real variability, so bands with
        deep eclipses can read far above 1 even with correct uncertainties.
    method, backend:
        Which search produced the result (e.g. ``"binned"`` / ``"cpu"``), or ``None`` for
        results built by hand.
    options:
        The resolved :class:`SearchOptions` (sign, ``min_points``, fast/coarse settings,
        ``rescale_errors``, requested backend and any automatic CPU fallback).
    evaluated:
        Boolean array over :attr:`frequency`, or ``None`` when every frequency was
        evaluated. For a coarse-to-fine search the False entries hold interpolated power.
    chi2_flat:
        Total chi^2 of the flat (constant per band) model, so that
        ``delta_chi2 = power * chi2_flat`` (with ``rescale_errors``, in rescaled errors).
    q_min, q_max, nbins, widened:
        Per frequency: the duty-cycle limits and bin count searched (``nbins`` is ``None``
        for the sparse search), and whether a range was widened so that a whole number of
        bins fits. ``None`` for results built by hand.
    """

    frequency: Array
    power: Array
    best_frequency: float
    best_period: float
    best_t0: float
    best_duration: float
    best_depth: float | Array
    best_power: float
    bands: tuple[str, ...] | None = None
    n_bands_used: npt.NDArray[np.int64] | None = None
    band_chi2_red: Array | None = None
    method: str | None = None
    backend: str | None = None
    options: SearchOptions | None = None
    evaluated: npt.NDArray[np.bool_] | None = None
    q_min: Array | None = None
    q_max: Array | None = None
    nbins: npt.NDArray[np.int32] | None = None
    widened: npt.NDArray[np.bool_] | None = None
    chi2_flat: float = math.nan

    @property
    def delta_chi2(self) -> Array:
        """``Delta chi^2`` of the best box at each frequency, ``power * chi2_flat``.

        Comparable between light curves, unlike ``power``. NaN for hand-built results.
        """
        return self.power * self.chi2_flat

    def q_bounds(self, frequency: Array | float) -> tuple[Array, Array]:
        """``(q_min, q_max)`` the search used at ``frequency``.

        The values of the nearest searched frequency; frequencies outside the searched
        range (or a result without duration ranges) give NaN.
        """
        f = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
        lo = np.full(f.shape, np.nan)
        hi = np.full(f.shape, np.nan)
        if self.q_min is None or self.q_max is None:
            return lo, hi
        order = np.argsort(self.frequency, kind="stable")
        grid = self.frequency[order]
        right = np.clip(np.searchsorted(grid, f), 0, grid.size - 1)
        left = np.maximum(right - 1, 0)
        near = np.where(np.abs(grid[left] - f) <= np.abs(grid[right] - f), left, right)
        inside = (f >= grid[0]) & (f <= grid[-1])
        lo[inside] = self.q_min[order[near[inside]]]
        hi[inside] = self.q_max[order[near[inside]]]
        return lo, hi

    @property
    def has_solution(self) -> bool:
        """True if a window with positive power was found (``best_power > 0``).

        This says nothing about statistical significance. When it is False the ``best_*``
        fields refer to the first trial frequency and should not be used.
        """
        return bool(self.best_power > 0.0)

    @property
    def period(self) -> Array:
        """Trial periods (days), i.e. ``1 / frequency``."""
        return 1.0 / self.frequency
