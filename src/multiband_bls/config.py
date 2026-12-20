"""Search configuration: :class:`SearchConfig` and the stellar-density duration prior."""

from __future__ import annotations

__all__ = ["DensityPrior", "SearchConfig", "Method", "Backend", "Sign"]

import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from ._validate import _MAX_NBINS, _check_fraction
from .density import density_duration_bounds, density_frequency_grid
from .engine import DurationSpec

logger = logging.getLogger(__name__)

Array = npt.NDArray[np.float64]

Method = Literal["sparse", "binned", "fast"]
Backend = Literal["cpu", "gpu", "auto"]
#: Which signal to keep, as the in-window deviation from the out-of-window baseline of the
#: input values: ``"positive"`` = above baseline (magnitudes: dimming/eclipses; fluxes:
#: brightening), ``"negative"`` = below baseline (fluxes: transits/eclipses).
Sign = Literal["both", "positive", "negative"]

_MIN_AUTO_NBINS, _MAX_AUTO_NBINS = 50, 500  # default clips, as reference.auto_nbins
_COLLAPSED_WIDEN = 1.05  # width given to a collapsed sparse range [q, q)


@dataclass(frozen=True)
class DensityPrior:
    """Allowed transit-duration range as a function of period, from a stellar-density range.

    A transit around a star of mean density ``rho`` has duty cycle ``q = T/P`` that scales
    as ``P^(-2/3)``. The prior turns an allowed density range into a period-dependent
    ``(q_lo, q_hi)``; a search then uses a separate width range and bin count for each
    frequency has its own range.

    Parameters
    ----------
    density_range :
        ``(rho_min, rho_max)`` of the host stars in solar densities (1.41 g/cm^3).
    duration_range :
        Allowed duration as a multiple of the central-transit duration: below 1 covers
        grazing / high-impact-parameter transits, above 1 the companion radius and
        eccentricity.
    q_cap :
        Upper limit on the duty cycles (bounds the cost at very short periods).
    q_floor :
        Optional lower limit on the duty cycles (``None``: none). Without it ``q_lo`` keeps
        falling as ``P^(-2/3)``; a floor stops the search resolving transits narrower than
        you can detect, and coarsens the frequency grid at long periods accordingly.
    bins_per_qmin, max_nbins :
        Automatic bin count of the binned methods, per frequency:
        ``round(bins_per_qmin / q_min)`` clipped to ``[50, max_nbins]``. Compact hosts such
        as white dwarfs need ``max_nbins`` in the thousands; on the GPU the shared memory
        bounds it. Ignored when ``nbins`` is given.
    """

    density_range: tuple[float, float]
    duration_range: tuple[float, float] = (0.1, 1.5)
    q_cap: float = 0.25
    q_floor: float | None = None
    bins_per_qmin: float = 5.0
    max_nbins: int = _MAX_AUTO_NBINS

    def __post_init__(self) -> None:
        if not (math.isfinite(self.bins_per_qmin) and self.bins_per_qmin >= 1.0):
            raise ValueError(f"bins_per_qmin must be >= 1, got {self.bins_per_qmin!r}.")
        if (isinstance(self.max_nbins, bool) or not isinstance(self.max_nbins, int)
                or not _MIN_AUTO_NBINS <= self.max_nbins <= _MAX_NBINS):
            raise ValueError(f"max_nbins must be an integer in [{_MIN_AUTO_NBINS}, "
                             f"{_MAX_NBINS}], got {self.max_nbins!r}.")
        density_duration_bounds(np.array([1.0]), self.density_range, self.duration_range,
                                self.q_cap, self.q_floor)  # validates the ranges

    @classmethod
    def from_rho_star(
        cls,
        rho_star: float | tuple[float, float],
        s_lo: float = 0.3,
        s_hi: float = 1.5,
        q_cap: float = 0.25,
        bins_per_qmin: float = 3.0,
        max_nbins: int = 2048,
    ) -> DensityPrior:
        """Prior for a star (or ``(lo, hi)`` range of stars) of known mean density.

        Searches ``s_lo .. s_hi`` times the central-transit duration of a host of density
        ``rho_star`` (solar units), capped at ``q_cap``. The defaults (3 bins in the
        shortest transit, up to 2048 bins) suit survey transit searches and differ from
        the constructor's (5 and 500).
        """
        pair = rho_star if isinstance(rho_star, tuple) else (rho_star, rho_star)
        return cls((float(pair[0]), float(pair[1])), (s_lo, s_hi), q_cap,
                   bins_per_qmin=bins_per_qmin, max_nbins=max_nbins)

    def bounds(self, frequency: Array | float) -> tuple[Array, Array]:
        """``(q_lo, q_hi)`` at ``frequency`` (1/day)."""
        return density_duration_bounds(frequency, self.density_range, self.duration_range,
                                       self.q_cap, self.q_floor)

    def grid(self, t: Array, p_min: float, p_max: float, oversample: float = 3.0) -> Array:
        """Frequency grid whose step follows the minimum duration (uniform in f^(1/3))."""
        return density_frequency_grid(t, p_min, p_max, self.density_range,
                                      self.duration_range, oversample, self.q_cap,
                                      self.q_floor)

    def spec(self, freqs: Array, *, binned: bool, nbins: int | None = None) -> DurationSpec:
        """The duration range (and bin count) at every frequency of ``freqs`` (any order).

        For binned methods ``nbins`` defaults to ``bins_per_qmin / q_lo``, clipped to
        ``[50, max_nbins]`` (hitting the upper clip is logged); where no whole number of
        bins then fits ``[q_lo, q_hi]``, ``q_max`` is widened to the nearest representable
        width so that every backend searches the same way. Widening never crosses
        ``q_cap``: at the cap ``q_min`` is lowered to the widest whole bin below it instead
        (only an ``nbins`` too small for any width ``<= q_cap`` exceeds it). A collapsed
        range for the sparse search (``q_min == q_max``, e.g. ``q_floor == q_cap``) gets
        ``q_min = q_max / 1.05`` (or, where that is below ``q_floor``, ``q_max = 1.05 q_min``).
        Either
        adjustment sets ``widened``.
        """
        q_min, q_max = (np.array(q, dtype=np.float64, ndmin=1) for q in self.bounds(freqs))
        if not binned:
            widened = q_min >= q_max
            # open downward; upward only where that would cross q_floor (and q_cap allows)
            floor = 0.0 if self.q_floor is None else self.q_floor
            up = (widened & (q_max / _COLLAPSED_WIDEN < floor)
                  & (q_min * _COLLAPSED_WIDEN <= self.q_cap))
            q_max = np.where(up, q_min * _COLLAPSED_WIDEN, q_max)
            q_min = np.where(widened & ~up, q_max / _COLLAPSED_WIDEN, q_min)
            return DurationSpec(q_min, q_max, widened)
        if nbins is not None:
            DurationSpec.check_nbins(nbins)
        if nbins is None:
            wanted = np.round(self.bins_per_qmin / q_min)
            nb = np.clip(wanted, _MIN_AUTO_NBINS, self.max_nbins).astype(np.int64)
            if np.any(wanted > self.max_nbins):
                logger.info(
                    "density prior: narrowest allowed duty cycle (%.2g) needs %d bins for "
                    "%g bins per transit; using %d. Raise max_nbins or pass nbins.",
                    q_min.min(), int(wanted.max()), self.bins_per_qmin, self.max_nbins)
        else:
            nb = np.full(q_min.shape, nbins, dtype=np.int64)

        def bounds_in_bins() -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
            # as _prep.width_bounds, element-wise
            lo = np.maximum(1, np.ceil(q_min * nb - 1e-9)).astype(np.int64)
            hi = np.minimum(nb, np.floor(q_max * nb + 1e-9)).astype(np.int64)
            return lo, hi

        DurationSpec.check_nbins(nb)
        kmi, kma = bounds_in_bins()
        widened = kmi > kma
        if np.any(widened):
            up = widened & (kmi / nb <= self.q_cap + 1e-12)  # next whole bin, within q_cap
            down = widened & ~up & (kma >= 1)                # at the cap: whole bin below
            over = widened & ~up & ~down                     # nbins too small for q_cap
            q_max = np.where(up, kmi / nb, q_max)
            q_min = np.where(down, kma / nb, q_min)
            q_max = np.where(over, np.minimum(kmi / nb, 0.999), q_max)
            kmi, kma = bounds_in_bins()
        return DurationSpec(q_min, q_max, widened, nb.astype(np.int32),
                            kmi.astype(np.int32), kma.astype(np.int32))


@dataclass(frozen=True)
class SearchConfig:
    """Search settings shared between grid construction and the search.

    ``q_min``/``q_max`` left as ``None`` resolve per method (``q_min=0.01``; ``q_max=0.15``
    for ``"sparse"``, ``0.10`` otherwise). A ``density_prior`` replaces them and is
    exclusive with explicit values.
    """

    q_min: float | None = None
    q_max: float | None = None
    nbins: int | None = None
    min_points: int = 3
    sign: Sign = "both"
    density_prior: DensityPrior | None = None

    def __post_init__(self) -> None:
        if self.density_prior is not None and (self.q_min is not None
                                               or self.q_max is not None):
            raise ValueError("density_prior replaces q_min/q_max: pass one or the other.")

    def resolve_q(self, method: str) -> tuple[float, float]:
        """``(q_min, q_max)`` with the per-method defaults filled in."""
        # explicit bounds go through the same numeric-type check as the legacy functions
        q_min = 0.01 if self.q_min is None else _check_fraction("q_min", self.q_min)
        q_max = (0.15 if method == "sparse" else 0.10) if self.q_max is None \
            else _check_fraction("q_max", self.q_max)
        return q_min, q_max

