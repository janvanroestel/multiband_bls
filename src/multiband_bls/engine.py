"""Search-engine contract shared by every method/backend, and the segment executor.

A search is ``prepare`` (validate, weight, merge, upload -- once) followed by ``run`` over
the frequency grid with a :class:`DurationSpec`: the duration range and bin count of *every*
frequency (constant for a fixed-q search). Backends
whose kernels only produce a periodogram (the fast CPU kernels and every GPU kernel) get
their best-fit epoch/duration/depth from ``refine`` -- run **once** at the global peak
against the already prepared host data -- while the exact CPU cores report it from ``run``.
"""

from __future__ import annotations

__all__ = [
    "CapabilityError",
    "BestFit",
    "Implementation",
    "Prepared",
    "RunOptions",
    "RunOutput",
    "DurationSpec",
    "execute",
]

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from ._common import _log_widths
from ._prep import variance_explained, width_bounds
from ._validate import _MAX_NBINS
from .result import BLSResult, SearchOptions

Array = npt.NDArray[np.float64]


class CapabilityError(ValueError):
    """The requested search exceeds a backend limit (not invalid input).

    ``bls(backend="auto")`` falls back to the CPU on this; an explicit ``backend="gpu"``
    surfaces it. It subclasses ``ValueError`` so existing handlers keep working.
    """


IntArray = npt.NDArray[np.int32]


@dataclass(frozen=True, eq=False)
class DurationSpec:
    """Duration range (fractions of the period) and bin count at every frequency.

    ``nbins``/``kmi``/``kma`` are the phase bins and the narrowest/widest box in bins
    (``None`` for the unbinned sparse search). The invariants the compiled cores rely on
    (they do not check bounds and wrap a window only once) are enforced here.
    """

    q_min: Array
    q_max: Array
    widened: npt.NDArray[np.bool_]  # the range was adjusted so that a width fits
    nbins: IntArray | None = None
    kmi: IntArray | None = None
    kma: IntArray | None = None
    #: derived tables, private: the compiled cores index with them unchecked
    _cache: dict[Any, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        size = self.q_min.shape[0]
        arrays = (self.q_max, self.widened, self.nbins, self.kmi, self.kma)
        if any(a is not None and a.shape != (size,) for a in arrays):
            raise ValueError("DurationSpec: arrays must all have one entry per frequency.")
        if self.nbins is None:
            return
        nb, kmi, kma = self.nbins, self.kmi, self.kma
        if kmi is None or kma is None:
            raise ValueError("DurationSpec: nbins needs kmi and kma.")
        if not (nb.dtype == kmi.dtype == kma.dtype == np.int32):
            raise ValueError("DurationSpec: nbins, kmi and kma must be int32.")
        if size and not (np.all(kmi >= 1) and np.all(kmi <= kma) and np.all(kma <= nb)
                         and np.all(nb <= _MAX_NBINS)):
            raise ValueError(f"DurationSpec: need 1 <= kmi <= kma <= nbins <= {_MAX_NBINS}.")

    def __len__(self) -> int:
        return int(self.q_min.shape[0])

    @staticmethod
    def check_nbins(nbins: Any) -> None:
        """Raise unless ``nbins`` (before any narrowing to int32) is in the cores' range."""
        nb = np.asarray(nbins)
        if nb.dtype.kind not in "iu" or (nb.size and not (nb.min() >= 1
                                                          and nb.max() <= _MAX_NBINS)):
            raise ValueError(f"DurationSpec: nbins must be integers in [1, {_MAX_NBINS}].")

    @classmethod
    def fixed(cls, size: int, q_min: float, q_max: float,
              nbins: int | None = None) -> DurationSpec:
        """The same range and bin count at all ``size`` frequencies."""
        lo, hi = np.full(size, float(q_min)), np.full(size, float(q_max))
        widened = np.zeros(size, dtype=bool)
        if nbins is None:
            return cls(lo, hi, widened)
        cls.check_nbins(nbins)
        kmi, kma = width_bounds(nbins, q_min, q_max)  # raises if no whole width fits
        return cls(lo, hi, widened, np.full(size, nbins, np.int32),
                   np.full(size, kmi, np.int32), np.full(size, kma, np.int32))

    def take(self, index: Any) -> DurationSpec:
        """A writable copy of the entries at ``index`` (an index array or slice)."""
        def pick(a: Any) -> Any:
            return None if a is None else np.array(a[index])
        return DurationSpec(pick(self.q_min), pick(self.q_max), pick(self.widened),
                            pick(self.nbins), pick(self.kmi), pick(self.kma))

    @property
    def max_nbins(self) -> int:
        assert self.nbins is not None
        return int(self.nbins.max())

    def width_table(self, dlogq: float) -> tuple[IntArray, IntArray, IntArray]:
        """``(widths, offsets, profile)`` of the fast kernels' log-spaced trial widths.

        Frequency ``i`` tries ``widths[offsets[p]:offsets[p + 1]]`` with ``p = profile[i]``;
        frequencies with the same ``(kmi, kma)`` share a profile. Built once per ``dlogq``.
        """
        key = ("widths", float(dlogq))
        if key not in self._cache:
            assert self.kmi is not None and self.kma is not None
            packed = (self.kmi.astype(np.int64) << 32) | self.kma.astype(np.int64)
            # neighbouring frequencies share (kmi, kma): sort only the runs, not every entry
            starts = np.concatenate(([0], np.flatnonzero(np.diff(packed)) + 1))
            pairs, run_profile = np.unique(packed[starts], return_inverse=True)
            inverse = np.repeat(run_profile.ravel(), np.diff(starts, append=packed.size))
            lists = [_log_widths(int(p >> 32), int(p & 0xFFFFFFFF), dlogq) for p in pairs]
            ends = np.concatenate(([0], np.cumsum([w.size for w in lists], dtype=np.int64)))
            if ends[-1] > np.iinfo(np.int32).max:
                raise ValueError("DurationSpec: width table too large; raise dlogq.")
            widths = (np.concatenate(lists) if lists else np.empty(0)).astype(np.int32)
            table = (np.ascontiguousarray(widths), ends.astype(np.int32),
                     np.ascontiguousarray(inverse, dtype=np.int32))
            for a in table:  # the compiled cores index with these unchecked
                a.flags.writeable = False
            self._cache[key] = table
        return self._cache[key]  # type: ignore[no-any-return]


@dataclass(frozen=True)
class RunOptions:
    """Execution options common to all backends (validated by the entry points)."""

    min_points: int = 3
    sign: float = 0.0  # kernels' -1/0/+1
    sign_name: str = "both"
    dlogq: float = 0.3
    n_threads: int = 1
    coarse_factor: int = 1
    n_refine: int = 20
    compute_n_bands_used: bool = True


@dataclass(frozen=True)
class BestFit:
    """Best window of a run: frequency, epoch, duration, depth(s) and raw statistic."""

    frequency: float
    t0: float
    duration: float
    depth: float | Array
    sr: float  # raw (unnormalised) statistic; 0 when no window passed the cuts


@dataclass
class RunOutput:
    """What one ``run`` returns. Never stored on the shared :class:`Prepared` state."""

    power: Array  # raw, unnormalised power at the frequencies
    best: BestFit | None = None  # exact cores report their best window directly
    n_bands_used: npt.NDArray[np.int64] | None = None
    evaluated: npt.NDArray[np.bool_] | None = None  # coarse search: False = interpolated


class Prepared:
    """Data prepared once per search execution; backends subclass it with their arrays."""

    def __init__(self, denom: float, labels: tuple[str, ...] | None = None,
                 band_chi2_red: Array | None = None) -> None:
        self.denom = denom  # flat-model chi^2 normalising the raw power
        # total flat-model chi^2 (scale-free); differs from denom only for one band, whose
        # weights are normalised
        self.chi2_flat = denom
        self.flux_scale = 1.0  # units of the preprocessed y (window sums are in these)
        self.t_offset = 0.0  # time subtracted before folding (the fast methods' median)
        self.labels = labels
        self.band_chi2_red = band_chi2_red


#: ``(power, start_bin, width_bins, sums[freq, band, (count, sum wx, sum w)])`` of the best
#: window at each of a few frequencies (fast methods; raw statistic, preprocessed units),
#: as arrays of the backend (CuPy arrays stay on the device).
Windows = tuple[Array, "npt.NDArray[np.int32]", "npt.NDArray[np.int32]", Array]


class Implementation(ABC):
    """One (method, backend, single/multiband) search."""

    method: str
    backend: str
    multiband: bool
    exact: bool  # True: run() returns the best window; False: refine() is needed

    @abstractmethod
    def check_frequencies(self, prep: Prepared, freqs: Array, opts: RunOptions) -> None:
        """Frequency-dependent checks over the whole grid (phase range, int32 sizes)."""

    @abstractmethod
    def run(self, prep: Prepared, freqs: Array, spec: DurationSpec,
            opts: RunOptions) -> RunOutput:
        """Search ``freqs``; ``spec`` has one entry per frequency."""

    def refine(self, prep: Prepared, freq: float, spec: DurationSpec,
               opts: RunOptions) -> BestFit:  # pragma: no cover - exact backends
        raise NotImplementedError(f"{type(self).__name__} reports its best fit from run()")


def execute(
    impl: Implementation,
    prep: Prepared,
    freqs: Array,
    spec: DurationSpec,
    opts: RunOptions,
    info: SearchOptions | None = None,
) -> BLSResult:
    """Run ``impl`` over ``freqs`` and assemble a :class:`BLSResult`.

    ``power`` follows the caller's frequency order. If nothing passed the cuts anywhere,
    ``best_*`` refer to the caller's first frequency (the :class:`BLSResult` contract).
    ``info`` carries the caller-level options (requested backend, fallback reason,
    ``rescale_errors``) into :attr:`BLSResult.options`.
    """
    if len(spec) != freqs.shape[0]:
        raise ValueError("DurationSpec must have one entry per frequency.")
    impl.check_frequencies(prep, freqs, opts)
    out = impl.run(prep, freqs, spec, opts)
    power = variance_explained(out.power, prep.denom)
    n_used = (np.asarray(out.n_bands_used)
              if impl.multiband and out.n_bands_used is not None else None)
    evaluated = out.evaluated
    if evaluated is not None and evaluated.all():
        evaluated = None
    options = SearchOptions(
        sign=opts.sign_name, min_points=opts.min_points,
        dlogq=opts.dlogq if impl.method == "fast" else None,
        coarse_factor=opts.coarse_factor if impl.method == "fast" else 1,
        n_refine=opts.n_refine, rescale_errors=info.rescale_errors if info else False,
        requested_backend=info.requested_backend if info else None,
        fallback=info.fallback if info else None)

    if impl.exact:
        best = out.best
        assert best is not None
        best_power = float(variance_explained(np.array([best.sr]), prep.denom)[0])
        freq, depth = best.frequency, best.depth
        t0, dur = best.t0, best.duration
    else:
        # interpolated (unevaluated) power is a fill-in, never a candidate; with nothing
        # positive anywhere the best_* fields refer to the caller's first frequency
        candidates = power if evaluated is None else np.where(evaluated, power, -np.inf)
        idx = int(np.argmax(candidates))
        if candidates[idx] <= 0.0:
            idx = 0
        freq = float(freqs[idx])
        fit = impl.refine(prep, freq, spec.take(slice(idx, idx + 1)), opts)
        best_power = float(power[idx])
        t0, dur, depth = fit.t0, fit.duration, fit.depth

    return BLSResult(
        frequency=freqs,
        power=power,
        best_frequency=float(freq),
        best_period=float(1.0 / freq),
        best_t0=float(t0),
        best_duration=float(dur),
        best_depth=depth,
        best_power=best_power,
        chi2_flat=prep.chi2_flat,
        bands=prep.labels,
        n_bands_used=n_used,
        # a copy: the result must not alias state a later search re-reads
        band_chi2_red=None if prep.band_chi2_red is None else prep.band_chi2_red.copy(),
        method=impl.method,
        backend=impl.backend,
        q_min=spec.q_min.copy(),
        q_max=spec.q_max.copy(),
        nbins=None if spec.nbins is None else spec.nbins.copy(),
        widened=spec.widened.copy(),
        options=options,
        evaluated=evaluated,
    )
