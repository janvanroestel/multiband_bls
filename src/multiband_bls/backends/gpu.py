"""GPU backends (CuPy): the CUDA kernels in :mod:`multiband_bls.gpu` behind the engine contract.

``prepare`` validates, weights and uploads the data once; ``run`` launches the kernel for one
segment. Kernels only produce a periodogram (and, for the multiband ones, per-frequency
band counts), so the best fit comes from a single exact CPU refit at the global peak
(``refine``) on the host copy kept in the prepared state.
"""

from __future__ import annotations

__all__ = ["IMPLEMENTATIONS"]

import logging
from typing import Any

import numpy as np
import numpy.typing as npt

from .. import _eebls, _meebls  # type: ignore[attr-defined]
from .. import gpu as _k
from .._common import (
    _check_phase_range,
    _coarse_active,
    _coarse_eval,
    _flux_scale,
    _merge_bands,
    _preprocess_single,
    _scale_bands,
)
from .._prep import _prepare_bands
from .._validate import _validate_light_curve
from ..engine import (
    BestFit,
    CapabilityError,
    DurationSpec,
    Implementation,
    Prepared,
    RunOptions,
    RunOutput,
    Windows,
)

logger = logging.getLogger(__name__)

Array = npt.NDArray[np.float64]


class _GpuPrep(Prepared):
    """Device arrays plus the host copy used for the exact best-fit refit."""

    def __init__(self, denom: float, labels: tuple[str, ...] | None = None,
                 chi2_red: Array | None = None) -> None:
        super().__init__(denom, labels, chi2_red)
        self.dev: dict[str, Any] = {}
        self.host: dict[str, Any] = {}


# The fast kernels keep window sums and their squares in float32 (range ~1e-38..3e38). In
# units of the median uncertainty the mean-subtracted signal must therefore stay within
# these bounds (squares of sums <= amp**2 / min(r(1-r)) must neither overflow nor flush to
# zero); conservative, since anything beyond them is either a hopeless signal-to-noise or an
# absurd amplitude. The CPU searches have no such limit and ``backend="auto"`` falls back.
_FAST_AMP_MIN, _FAST_AMP_MAX = 1e-15, 1e14
_FAST_WEIGHT_MIN = 1e-30  # smallest normalised point weight the float32 kernels can hold


_FAST_SUM_MIN, _FAST_SUM_MAX = 1e-17, 1e18  # weighted sums are squared in float32


def _check_fast_signal_range(wx: Array, w_hat: Array, name: str,
                             w_totals: Array | None = None) -> None:
    """Raise :class:`CapabilityError` unless float32 arithmetic is safe for this signal."""
    sums = [float(np.max(np.abs(wx)))] if wx.size else []
    if w_totals is not None and np.size(w_totals):
        sums += [float(np.min(w_totals)), float(np.max(w_totals))]
    if any(v != 0.0 and not _FAST_SUM_MIN <= v <= _FAST_SUM_MAX for v in sums):
        raise CapabilityError(
            f"{name}: weighted sums fall outside the float32-safe range "
            f"[{_FAST_SUM_MIN:g}, {_FAST_SUM_MAX:g}] of the fast kernels (heteroscedastic "
            "uncertainties span too many orders of magnitude); use the binned GPU or CPU search."
        )
    amp = float(np.max(np.abs(wx) / w_hat)) if wx.size else 0.0
    if amp != 0.0 and not _FAST_AMP_MIN <= amp <= _FAST_AMP_MAX:
        raise CapabilityError(
            f"{name}: the mean-subtracted signal reaches {amp:.3g} median uncertainties, "
            f"outside the float32-safe range [{_FAST_AMP_MIN:g}, {_FAST_AMP_MAX:g}] (squared "
            "window sums would overflow or flush to zero); use the binned GPU or CPU search."
        )
    if wx.size and float(np.min(w_hat)) < _FAST_WEIGHT_MIN:
        raise CapabilityError(
            f"{name}: point weights span more than the float32 range of the fast kernels; "
            "use the binned GPU or CPU search."
        )


def _shift_epoch(t0: float, dur: float, freq: float, offset: float) -> float:
    return float((t0 + offset) % (1.0 / freq)) if dur > 0.0 else float(t0)


class _GpuBase(Implementation):
    backend = "gpu"
    fname: str

    def check_frequencies(self, prep: Prepared, freqs: Array, opts: RunOptions) -> None:
        p: Any = prep
        _check_phase_range(p.host["t_raw"], freqs)
        _k._check_int32_sizes(p.host["t_raw"].shape[0], freqs.size, self.fname)


def _bins_on_device(spec: DurationSpec) -> tuple[Any, Any, Any]:
    """``(nbins, kmi, kma)`` as device arrays, uploaded once per spec."""
    if "bins_dev" not in spec._cache:
        import cupy as cp

        spec._cache["bins_dev"] = tuple(
            cp.asarray(a, dtype=cp.int32) for a in (spec.nbins, spec.kmi, spec.kma))
    return spec._cache["bins_dev"]  # type: ignore[no-any-return]


def _widths_on_device(spec: DurationSpec, dlogq: float) -> tuple[Any, Any, Any, Any]:
    """``(nbins, widths, offsets, profile)`` as device arrays, uploaded once per spec."""
    key = ("widths_dev", float(dlogq))
    if key not in spec._cache:
        import cupy as cp

        widths, offsets, profile = spec.width_table(dlogq)
        spec._cache[key] = (_bins_on_device(spec)[0], cp.asarray(widths), cp.asarray(offsets),
                           cp.asarray(profile))
    return spec._cache[key]  # type: ignore[no-any-return]


def _check_shared(shared: int, kernel: Any, name: str, detail: str) -> None:
    """Raise :class:`CapabilityError` if ``shared`` bytes exceed the device's limit."""
    smem_cap = kernel.max_dynamic_shared_size_bytes
    if shared > smem_cap:
        raise CapabilityError(
            f"{name} needs {shared} B of dynamic shared memory ({detail}) but the device "
            f"allows {smem_cap} B; reduce nbins or n_bands."
        )


# --------------------------------------------------------------------------- #
# Exact (binned) kernels                                                       #
# --------------------------------------------------------------------------- #
class BinnedGpuSingle(_GpuBase):
    method, multiband, exact = "binned", False, False
    fname = "eebls_gpu"

    def prepare(self, data: Any, rescale_errors: bool = False) -> _GpuPrep:
        import cupy as cp

        t, y, dy = _validate_light_curve(*data)
        _k._kernels()
        wx, w_hat, yy = _preprocess_single(y, dy)
        prep = _GpuPrep(yy)
        prep.chi2_flat = yy * float(np.sum(1.0 / dy ** 2))
        prep.host.update(t_raw=t, wx=wx, w_hat=w_hat)
        prep.dev.update(t=cp.asarray(t, dtype=cp.float64), wx=cp.asarray(wx, dtype=cp.float64),
                        w=cp.asarray(w_hat, dtype=cp.float64))
        return prep

    def run(self, prep: Any, freqs: Array, spec: DurationSpec, opts: RunOptions) -> RunOutput:
        import cupy as cp

        nbins = spec.max_nbins
        d = prep.dev
        f_d = cp.asarray(freqs, dtype=cp.float64)
        nf = int(f_d.size)
        nb_d, kmi_d, kma_d = _bins_on_device(spec)
        shared = 3 * nbins * 8  # ybin/rbin/cbin (float64)
        _check_shared(shared, _k._single_kernel, "eebls_gpu", f"3 * nbins={nbins} * 8")
        power_d = cp.empty(nf, dtype=cp.float64)
        _k._single_kernel(
            (min(nf, 2048),), (_k._THREADS,),
            (d["t"], d["wx"], d["w"], np.int32(d["t"].size), np.int32(nf), f_d,
             nb_d, kmi_d, kma_d,
             np.int32(min(opts.min_points, d["t"].size + 1)), power_d,
             np.float64(opts.sign)),
            shared_mem=shared)
        return RunOutput(cp.asnumpy(power_d))

    def refine(self, prep: Any, freq: float, spec: DurationSpec, opts: RunOptions) -> BestFit:
        h = prep.host
        _, _, t0, dur, depth, sr = _eebls.eebls_grid(
            np.ascontiguousarray(h["t_raw"]), h["wx"], h["w_hat"], np.array([freq]),
            spec.nbins, spec.kmi, spec.kma, opts.min_points, opts.sign)
        return BestFit(freq, float(t0), float(dur), float(depth), float(sr))


class BinnedGpuMulti(_GpuBase):
    method, multiband, exact = "binned", True, False
    fname = "multiband_eebls_gpu"

    def prepare(self, data: Any, rescale_errors: bool = False) -> _GpuPrep:
        import cupy as cp

        bands, chi2_red = _prepare_bands(data, rescale_errors)
        _k._kernels()
        t_all, wx, w, band, labels, w_totals, chi2_flat = _merge_bands(bands)
        prep = _GpuPrep(chi2_flat, labels, chi2_red)
        prep.host.update(t_raw=t_all, wx=wx, w=w, band=band, band_w=w_totals,
                         n_bands=len(labels))
        prep.n_bands = len(labels)  # type: ignore[attr-defined]
        if prep.n_bands > _k._MAX_BANDS:  # type: ignore[attr-defined]
            raise CapabilityError(f"GPU multiband kernel supports up to {_k._MAX_BANDS} bands")
        prep.dev.update(
            t=cp.asarray(t_all, dtype=cp.float64), wx=cp.asarray(wx, dtype=cp.float64),
            w=cp.asarray(w, dtype=cp.float64), band=cp.asarray(band, dtype=cp.int32),
            bw=cp.asarray(w_totals, dtype=cp.float64),
            bn=cp.asarray(np.bincount(band, minlength=len(labels)), dtype=cp.int32))
        return prep

    def run(self, prep: Any, freqs: Array, spec: DurationSpec, opts: RunOptions) -> RunOutput:
        import cupy as cp

        nbins = spec.max_nbins
        d, n_bands = prep.dev, prep.n_bands
        f_d = cp.asarray(freqs, dtype=cp.float64)
        nf = int(f_d.size)
        power_d = cp.empty(nf, dtype=cp.float64)
        k_d = cp.zeros(nf, dtype=cp.int32)
        nb_d, kmi_d, kma_d = _bins_on_device(spec)
        multi_kernel = _k._multi_kernel_for(n_bands)
        shared = 3 * n_bands * nbins * 8
        _check_shared(shared, multi_kernel, "multiband_eebls_gpu",
                      f"3 * n_bands={n_bands} * nbins={nbins} * 8")
        multi_kernel(
            (min(nf, 2048),), (_k._THREADS,),
            (d["t"], d["wx"], d["w"], d["band"], d["bw"], d["bn"], np.int32(d["t"].size),
             np.int32(n_bands), np.int32(nf), f_d, nb_d, kmi_d, kma_d,
             np.int32(min(opts.min_points, d["t"].size + 1)), power_d, k_d,
             np.float64(opts.sign)),
            shared_mem=shared)
        return RunOutput(cp.asnumpy(power_d), None, cp.asnumpy(k_d).astype(np.int64))

    def refine(self, prep: Any, freq: float, spec: DurationSpec, opts: RunOptions) -> BestFit:
        h = prep.host
        _, _, t0, dur, depths, sr, _ = _meebls.meebls_grid(
            np.ascontiguousarray(h["t_raw"]), h["wx"], h["w"], h["band"], prep.n_bands,
            np.array([freq]), spec.nbins, spec.kmi, spec.kma,
            opts.min_points, np.ascontiguousarray(h["band_w"]), opts.sign)
        return BestFit(freq, float(t0), float(dur), np.asarray(depths), float(sr))


# --------------------------------------------------------------------------- #
# Fast (prefix-sum, log-width, float32) kernels                                #
# --------------------------------------------------------------------------- #
class FastGpuSingle(_GpuBase):
    method, multiband, exact = "fast", False, False
    fname = "eebls_gpu_fast"

    def prepare(self, data: Any, rescale_errors: bool = False) -> _GpuPrep:
        import cupy as cp

        t, y, dy = _validate_light_curve(*data)
        if t.shape[0] >= _k._MAX_FAST_POINTS:
            raise CapabilityError(
                f"eebls_gpu_fast supports fewer than {_k._MAX_FAST_POINTS} points "
                f"(float32 point counts), got {t.shape[0]}; use eebls_gpu."
            )
        _k._kernels()
        # Work in units of the median uncertainty so sy**2 and the band weights stay
        # inside float32 range for any flux scale; the power is scale-invariant.
        f_scale = _flux_scale([dy])
        # Preprocess in scaled units (squares of tiny/huge residuals must not under/overflow).
        # The exact host refit needs the *original-unit* preprocessing (mean subtraction on
        # a large baseline loses precision when done on scaled values), so it is done
        # lazily in refine(), once per search, as the legacy refit did.
        wx, w_hat, yy = _preprocess_single(np.asarray(y, dtype=np.float64) / f_scale,
                                           np.asarray(dy, dtype=np.float64) / f_scale)
        # in the units preprocessing ran in, so that it matches the kernel's statistic
        chi2_flat = yy * float(np.sum((f_scale / np.asarray(dy, dtype=np.float64)) ** 2))
        _check_fast_signal_range(wx, w_hat, self.fname)
        # Subtract the median so large JD values keep full precision in the two-float split.
        t_offset = float(np.median(t))
        t_hi, t_lo = _k._split_time(np.asarray(t, dtype=np.float64) - t_offset)
        prep = _GpuPrep(yy)
        prep.chi2_flat = chi2_flat
        prep.host.update(t_raw=t, t_offset=t_offset, t_c=np.asarray(t, dtype=np.float64)
                         - t_offset, y=y, dy=dy)
        prep.dev.update(thi=cp.asarray(t_hi, dtype=cp.float32),
                        tlo=cp.asarray(t_lo, dtype=cp.float32),
                        wx=cp.asarray(wx, dtype=cp.float32),
                        w=cp.asarray(w_hat, dtype=cp.float32))
        prep.flux_scale, prep.t_offset = f_scale, t_offset
        prep.band_n = np.array([t.shape[0]])  # type: ignore[attr-defined]
        return prep

    def check_frequencies(self, prep: Prepared, freqs: Array, opts: RunOptions) -> None:
        super().check_frequencies(prep, freqs, opts)
        p: Any = prep
        _k._check_fast_float32(p.host["t_c"], freqs, self.fname)

    def _kernel(self, spec: DurationSpec, with_arg: bool) -> tuple[Any, int]:
        nbins = spec.max_nbins
        # float32: ybin + rbin + cbin [nb] + warp_max[8] (+ int warp_arg[16])
        shared = (3 * nbins + (24 if with_arg else 8)) * 4
        kernel = _k._fast_single_kernel_for(shared, with_arg)
        _check_shared(shared, kernel, "eebls_gpu_fast", f"3 * nbins={nbins} * 4")
        return kernel, shared

    def _launch(self, prep: Any, f_d: Any, tables: Any, opts: RunOptions, power_d: Any,
                kernel: Any, shared: int, *extra: Any) -> None:
        d = prep.dev
        n, nf = int(d["thi"].size), int(f_d.size)
        nb_d, widths_d, offsets_d, profile_d = tables
        kernel(
            (min(nf, 2048),), (_k._THREADS,),
            (d["thi"], d["tlo"], d["wx"], d["w"], np.int32(n), np.int32(nf), f_d,
             nb_d, widths_d, offsets_d, profile_d,
             np.int32(min(opts.min_points, n + 1)), power_d, np.float32(opts.sign), *extra),
            shared_mem=shared)

    def launch(self, prep: Any, f_d: Any, spec: DurationSpec, opts: RunOptions,
               power_d: Any) -> None:
        """Queue the search of the device frequencies ``f_d`` into ``power_d``."""
        kernel, shared = self._kernel(spec, False)
        self._launch(prep, f_d, _widths_on_device(spec, opts.dlogq), opts, power_d, kernel,
                     shared)

    def run(self, prep: Any, freqs: Array, spec: DurationSpec, opts: RunOptions) -> RunOutput:
        import cupy as cp

        tables = _widths_on_device(spec, opts.dlogq)
        kernel, shared = self._kernel(spec, False)
        coarse = _coarse_active(freqs.size, opts.coarse_factor)

        def evaluate(i: npt.NDArray[np.intp]) -> Array:
            f_d = None if coarse else spec._cache.get("frequencies")  # a plan's upload
            if f_d is None:
                f_d = cp.asarray(freqs[i] if coarse else freqs, dtype=cp.float64)
            nb_d, widths_d, offsets_d, profile_d = tables
            if coarse:  # a subset of the frequencies: slice the per-frequency arrays
                i_d = cp.asarray(i)
                nb_d, profile_d = nb_d[i_d], profile_d[i_d]
            power_d = cp.empty(int(f_d.size), dtype=cp.float64)
            self._launch(prep, f_d, (nb_d, widths_d, offsets_d, profile_d), opts, power_d,
                         kernel, shared)
            return cp.asnumpy(power_d)

        power, evaluated = _coarse_eval(evaluate, freqs, opts.coarse_factor, opts.n_refine)
        return RunOutput(power, evaluated=evaluated)

    def windows(self, prep: Any, freqs: Array, spec: DurationSpec,
                opts: RunOptions) -> Windows:
        import cupy as cp

        kernel, shared = self._kernel(spec, True)
        nf = freqs.size
        power_d = cp.empty(nf, dtype=cp.float64)
        arg_d = cp.empty((nf, 2), dtype=cp.int32)
        sums_d = cp.empty((nf, 1, 3), dtype=cp.float32)
        self._launch(prep, cp.asarray(freqs, dtype=cp.float64),
                     _widths_on_device(spec, opts.dlogq), opts, power_d, kernel, shared,
                     arg_d, sums_d)
        return power_d, arg_d[:, 0], arg_d[:, 1], sums_d

    def refine(self, prep: Any, freq: float, spec: DurationSpec, opts: RunOptions) -> BestFit:
        h = prep.host
        if "wx" not in h:  # original units, once per search (the first, only refit)
            h["wx"], h["w_hat"], _ = _preprocess_single(h["y"], h["dy"])
        _, _, t0, dur, depth, sr = _eebls.eebls_grid(
            np.ascontiguousarray(h["t_c"]), h["wx"], h["w_hat"], np.array([freq]),
            spec.nbins, spec.kmi, spec.kma, opts.min_points, opts.sign)
        return BestFit(freq, _shift_epoch(t0, dur, freq, h["t_offset"]), float(dur),
                       float(depth), float(sr))


class FastGpuMulti(_GpuBase):
    method, multiband, exact = "fast", True, False
    fname = "multiband_eebls_gpu_fast"

    def prepare(self, data: Any, rescale_errors: bool = False) -> _GpuPrep:
        import cupy as cp

        bands, chi2_red = _prepare_bands(data, rescale_errors)
        _k._kernels()
        # Median-uncertainty units keep sy**2 and the band weights inside float32 range
        # for any flux scale (the power is scale-invariant); the refit uses unscaled bands.
        f_scale = _flux_scale([b[2] for b in bands.values()])
        # Merge the scaled bands (as the kernels use them; squares of tiny/huge residuals
        # must not under/overflow). The exact host refit needs the original-unit merge, done
        # lazily in refine(), once per search, as the legacy refit did.
        t_all, wx_all, w_all, band_all, labels, w_totals, chi2_flat = _merge_bands(
            _scale_bands(bands, f_scale))
        _check_fast_signal_range(wx_all, w_all, self.fname, w_totals)
        n_bands = len(labels)
        if n_bands > _k._MAX_BANDS:
            raise CapabilityError(f"GPU multiband kernel supports up to {_k._MAX_BANDS} bands")
        if t_all.shape[0] >= _k._MAX_FAST_POINTS:
            raise CapabilityError(
                f"multiband_eebls_gpu_fast supports fewer than {_k._MAX_FAST_POINTS} points "
                f"(float32 point counts), got {t_all.shape[0]}; use multiband_eebls_gpu."
            )
        t_offset = float(np.median(t_all))
        t_hi, t_lo = _k._split_time(t_all - t_offset)
        prep = _GpuPrep(chi2_flat, labels, chi2_red)
        prep.n_bands = n_bands  # type: ignore[attr-defined]
        prep.host.update(t_raw=t_all, t_offset=t_offset, t_c=t_all - t_offset, bands=bands)
        prep.dev.update(thi=cp.asarray(t_hi, dtype=cp.float32),
                        tlo=cp.asarray(t_lo, dtype=cp.float32),
                        wx=cp.asarray(wx_all, dtype=cp.float32),
                        w=cp.asarray(w_all, dtype=cp.float32),
                        band=cp.asarray(band_all, dtype=cp.int32),
                        bw=cp.asarray(w_totals, dtype=cp.float64))
        prep.flux_scale, prep.t_offset = f_scale, t_offset
        prep.band_n = np.bincount(band_all, minlength=n_bands)  # type: ignore[attr-defined]
        return prep

    def check_frequencies(self, prep: Prepared, freqs: Array, opts: RunOptions) -> None:
        super().check_frequencies(prep, freqs, opts)
        p: Any = prep
        _k._check_fast_float32(p.host["t_c"], freqs, self.fname)

    def _kernel(self, prep: Any, spec: DurationSpec, with_k: bool,
                with_arg: bool) -> tuple[Any, int]:
        nbins, n_bands = spec.max_nbins, prep.n_bands
        # float32: ybin + rbin + cbin (per band) + warp_max[8] (+ int warp_k/warp_arg)
        n_extra = 24 if with_arg else (16 if with_k else 8)
        shared = (3 * n_bands * nbins + n_extra) * 4
        kernel = _k._fast_multi_kernel_for(n_bands, with_k, shared, with_arg)
        _check_shared(shared, kernel, "multiband_eebls_gpu_fast",
                      f"(3 * n_bands={n_bands} * nbins={nbins} + {n_extra}) * 4")
        return kernel, shared

    def _launch(self, prep: Any, f_d: Any, tables: Any, opts: RunOptions, power_d: Any,
                k_d: Any, kernel: Any, shared: int, *extra: Any) -> None:
        d = prep.dev
        n, nf = int(d["thi"].size), int(f_d.size)
        nb_d, widths_d, offsets_d, profile_d = tables
        kernel(
            (min(nf, 2048),), (_k._THREADS,),
            (d["thi"], d["tlo"], d["wx"], d["w"], d["band"], d["bw"], np.int32(n),
             np.int32(prep.n_bands), np.int32(nf), f_d, nb_d, widths_d, offsets_d,
             profile_d, np.int32(min(opts.min_points, n + 1)), power_d, k_d,
             np.float32(opts.sign), *extra),
            shared_mem=shared)

    def launch(self, prep: Any, f_d: Any, spec: DurationSpec, opts: RunOptions,
               power_d: Any) -> None:
        """Queue the search of the device frequencies ``f_d`` into ``power_d``."""
        import cupy as cp

        kernel, shared = self._kernel(prep, spec, False, False)
        self._launch(prep, f_d, _widths_on_device(spec, opts.dlogq), opts, power_d,
                     cp.zeros(1, dtype=cp.int32), kernel, shared)

    def run(self, prep: Any, freqs: Array, spec: DurationSpec, opts: RunOptions) -> RunOutput:
        import cupy as cp

        # n_bands_used is undefined at interpolated frequencies; it is still available when
        # the grid is too short for the coarse search to skip any frequency.
        coarse = _coarse_active(freqs.size, opts.coarse_factor)
        with_k = opts.compute_n_bands_used and not coarse
        tables = _widths_on_device(spec, opts.dlogq)
        kernel, shared = self._kernel(prep, spec, with_k, False)
        k_out: list[npt.NDArray[np.int32]] = []

        def evaluate(i: npt.NDArray[np.intp]) -> Array:
            f_d = None if coarse else spec._cache.get("frequencies")  # a plan's upload
            if f_d is None:
                f_d = cp.asarray(freqs[i] if coarse else freqs, dtype=cp.float64)
            nf = int(f_d.size)
            nb_d, widths_d, offsets_d, profile_d = tables
            if coarse:  # a subset of the frequencies: slice the per-frequency arrays
                i_d = cp.asarray(i)
                nb_d, profile_d = nb_d[i_d], profile_d[i_d]
            power_d = cp.empty(nf, dtype=cp.float64)
            # k output; a 1-element placeholder when the kernel is compiled without WITH_K
            k_d = cp.zeros(nf if with_k else 1, dtype=cp.int32)
            self._launch(prep, f_d, (nb_d, widths_d, offsets_d, profile_d), opts, power_d,
                         k_d, kernel, shared)
            if with_k:
                k_out.append(cp.asnumpy(k_d))
            return cp.asnumpy(power_d)

        power, evaluated = _coarse_eval(evaluate, freqs, opts.coarse_factor, opts.n_refine)
        # (a full evaluation, i.e. no coarse search, is one call over the whole grid)
        return RunOutput(power, None, k_out[0].astype(np.int64) if with_k else None,
                         evaluated)

    def windows(self, prep: Any, freqs: Array, spec: DurationSpec,
                opts: RunOptions) -> Windows:
        import cupy as cp

        kernel, shared = self._kernel(prep, spec, False, True)
        nf = freqs.size
        power_d = cp.empty(nf, dtype=cp.float64)
        arg_d = cp.empty((nf, 2), dtype=cp.int32)
        sums_d = cp.empty((nf, prep.n_bands, 3), dtype=cp.float32)
        self._launch(prep, cp.asarray(freqs, dtype=cp.float64),
                     _widths_on_device(spec, opts.dlogq), opts, power_d,
                     cp.zeros(1, dtype=cp.int32), kernel, shared, arg_d, sums_d)
        return power_d, arg_d[:, 0], arg_d[:, 1], sums_d

    def refine(self, prep: Any, freq: float, spec: DurationSpec, opts: RunOptions) -> BestFit:
        h = prep.host
        if "wx" not in h:  # original units, once per search (the first, only refit)
            _, h["wx"], h["w"], h["band"], _, h["band_w"], _ = _merge_bands(h["bands"])
        _, _, t0, dur, depths, sr, _ = _meebls.meebls_grid(
            np.ascontiguousarray(h["t_c"]), h["wx"], h["w"], h["band"], prep.n_bands,
            np.array([freq]), spec.nbins, spec.kmi, spec.kma,
            opts.min_points, np.ascontiguousarray(h["band_w"]), opts.sign)
        return BestFit(freq, _shift_epoch(t0, dur, freq, h["t_offset"]), float(dur),
                       np.asarray(depths), float(sr))


IMPLEMENTATIONS: list[type[Implementation]] = [
    BinnedGpuSingle, BinnedGpuMulti, FastGpuSingle, FastGpuMulti,
]
