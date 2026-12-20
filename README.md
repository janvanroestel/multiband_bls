# multiband_bls

Fast multiband Box-fitting Least Squares (BLS) for multi-band photometric surveys
(e.g. Vera Rubin Observatory, BlackGEM, ZTF), with both **Cython (CPU)** and **CUDA (GPU)**
backends. Designed for eclipse-like signals that have a significantly different depth
in different bands.

## Why multiband?
The multiband method searches for step-function-like signals in multiple bands
where the duration and phase of a signal is shared between bands, but the depth
of the step-function is different per band. The multiband search shares one 
grid of **period, epoch, and duration** across all bands while fitting a
**depth per band**, combined with **matched-filter weighting** 
(each band weighted by `W_b = Σ 1/σ²`) — the
generalized likelihood-ratio optimum for a shared transit shape with free per-band
depths.

This is relevant in two cases: the signal is intrinsically different per band
(e.g. eclipsing white dwarf–M-dwarf binaries), or extrinsic, where the flux calibration
of the light curves is not consistently normalised across bands.

Two algorithmic variants are provided:

| Variant | Complexity | When to use |
|---|---|---|
| **Sparse BLS (SBLS)** — unbinned, box edges at observed phases | `O(N²/freq)` | sparse surveys, `N ≲ few thousand` |
| **Binned BLS (eeBLS)** — classic phase-folded bins | `O(N/freq)` | dense surveys, large `N` |

Both report `power = Δχ²/χ²_flat` — the fraction of variance explained by the best
box, in `[0, 1]`.

### Interpreting `power`

`power` is a fractional variance, not a significance, and the package does not
compute false-alarm probabilities. In a multiband search, a band only contributes to a
trial window if it has data both inside and outside the box. For a *fixed* window and
correct uncertainties, each contributing band adds ~1 to `Δχ²` under pure noise, so the
noise level grows with the number of contributing bands `k`; multiband CPU results
report `k` per frequency in `BLSResult.n_bands_used`. Because `power` is maximised over
windows, this does not translate directly into a significance for the winning peak —
calibrate significance empirically (simulations on the actual cadence).

Band weights assume the quoted `dy` are correctly scaled. `BLSResult.band_chi2_red` is
the per-band flat-model χ²/dof, but genuine variability — above all a deep eclipse —
raises it too, potentially by a lot, so a high value does not by itself mean the errors
are underestimated. `rescale_errors=True` (opt-in) divides that out and can therefore
down-weight exactly the bands with the strongest eclipses; use it with care.

## Implementations

| Backend | Functions | Requirement |
|---|---|---|
| **Front door** | `bls` (dispatches to the functions below by `method` and `backend`), `bls_prepare` | the backend you select |
| **Cython (CPU)** | `sparse_bls`, `eebls`, `multiband_sparse_bls`, `multiband_eebls`, `eebls_fast`, `multiband_eebls_fast` | C compiler, Cython ≥ 3 |
| **CUDA (GPU)** | `eebls_gpu`, `eebls_gpu_fast`, `multiband_eebls_gpu`, `multiband_eebls_gpu_fast` | CuPy + CUDA GPU |
| Pure Python (reference) | `sparse_bls_reference`, `eebls_reference`, `multiband_sparse_bls_reference`, `multiband_eebls_reference` | NumPy only |

## Install

```bash
pip install -e .            # builds the four Cython extension modules
pip install -e '.[test]'    # + pytest, astropy (for the test suite)
```

Prebuilt wheels target Linux x86-64, CPython 3.10–3.13. On other platforms `pip`
builds from the source distribution, which needs a C compiler (the build always
compiles the Cython cores; Windows is untested). If the compiled cores cannot be
imported — e.g. when running from a source checkout without building — the four
exact CPU search functions (`sparse_bls`, `multiband_sparse_bls`, `eebls`,
`multiband_eebls`) fall back to the pure-Python reference implementations (~100× slower)
with a warning. `bls`, `bls_prepare`, `eebls_fast`, `multiband_eebls_fast` and the GPU
functions have no pure-Python version and raise `ImportError` when called.

GPU support requires CuPy; install separately for your CUDA version:
```bash
pip install cupy-cuda12x    # or cupy-cuda11x
```

## Input format

Single-band functions (`sparse_bls`, `eebls`, …) take three 1-D arrays `t`, `y`, `dy`
of equal length.

Multiband functions accept a `bands` dict that maps a label string to a `(t, y, dy)`
tuple:

```python
bands = {
    "u": (t_u, y_u, dy_u),
    "g": (t_g, y_g, dy_g),
    "r": (t_r, y_r, dy_r),
}
```

- **keys** — arbitrary band-label strings; passed through to `BLSResult.bands` and
  used to index `BLSResult.best_depth`
- **`t`** — observation times (days), 1-D float array
- **`y`** — magnitudes or fluxes, 1-D float array, same length as `t`
- **`dy`** — 1-sigma uncertainties, 1-D float array, same length as `t`

Bands may have different numbers of observations; the arrays do not need to be the
same length across bands.

### Conventions

- **Depth is signed, `in − out`**: positive for an eclipse in magnitudes, negative for
  an eclipse in flux. The statistic is squared, so the search responds to dimmings and
  brightenings alike — including opposite signs in different bands.
- **`best_t0` is the mid-eclipse epoch modulo the period**, in `[0, best_period)` on the
  time axis of the input `t`; add a multiple of the period to predict a specific eclipse.
- **A band's depth is only fitted where it is identifiable**: the band needs points both
  inside and outside the box. Otherwise its depth is NaN and it does not count in
  `n_bands_used`.
- **Points with identical phase are never split** between in- and out-of-eclipse (e.g.
  simultaneous multiband exposures).
- **Binned durations are rounded outward to whole bins**: the binned searches try box
  widths from `floor(q_min·nbins)` (at least 1) to `floor(q_max·nbins) + 1` bins.
- **No solution**: if no box passes the cuts at any frequency, `power` is all zero,
  `best_power == 0` and the `best_*` fields refer to the first trial frequency. Check
  `best_power > 0` before using them.

All entry points validate their input and raise `ValueError` (naming the band) for
non-finite values, `dy <= 0`, `dy` so extreme that `1/dy²` over/underflows, unequal
lengths, or empty arrays — remove bad points (e.g. with `np.isfinite`) before
searching. Values so large that the mean-subtracted signal or its χ² overflows are
rejected the same way. Frequencies must be finite and positive, `0 < q_min ≤ q_max < 1`,
`min_points` / `nbins` must be positive integers, and `nbins ≤ 100 000`.
`max|t| · max(frequency)` must stay below 1e15 cycles (subtract a reference epoch
from `t` if needed).

## Quick start

### One entry point: `bls()`

```python
from multiband_bls import DensityPrior, SearchConfig, bls

# data: (t, y, dy) for one band, or {label: (t, y, dy)} for several (shared period,
# epoch and duration; one depth per band)
res = bls(bands, p_min=0.12, p_max=0.28)                      # exhaustive "binned" search
res = bls(bands, p_min=0.12, p_max=0.28, method="fast")       # prefix sums, ~10x faster
print(res.best_period, res.method, res.backend, res.has_solution)
```

| `method` | what it is | `backend` |
|---|---|---|
| `"binned"` (default) | classic phase-binned BLS, exhaustive over integer-bin widths | cpu / gpu |
| `"fast"` | prefix sums and log-spaced widths: approximate in width resolution, much faster | cpu / gpu |
| `"sparse"` | unbinned, box edges at observed phases, `O(N²)` per period | cpu only |

`backend="auto"` (the default) uses the GPU when CuPy and a device are available and the
problem fits its limits, else the CPU -- always the *same method*. The backend actually
used is recorded in `res.backend`. `SearchConfig` holds `q_min`/`q_max`, `nbins`,
`min_points` and `sign`, and is shared between grid construction and the search.

**Stellar-density prior.** A transit's duty cycle scales as `P^(-2/3)` for a given host
density, so a fixed `(q_min, q_max)` tests widths no real transit can have:

```python
prior = DensityPrior(density_range=(0.2, 5.0))      # solar densities
res = bls(bands, p_min=0.1, p_max=10, method="fast",
          config=SearchConfig(density_prior=prior))  # grid and widths follow the prior
```

![DensityPrior parameters](figures/density_prior.png)

The figure (in the spirit of Fig. 5 of Hippke & Heller 2019, which restricts the TLS
search to the populated part of the period--duration plane) shows the duty cycle `q = T/P`
against period for `DensityPrior(density_range=(0.2, 5.0), duration_range=(0.1, 1.5))`.
A fixed `(q_min, q_max)` search (grey) covers the same widths at every period; the prior
(blue) follows `q ∝ P^(-2/3)`:

* `density_range=(rho_min, rho_max)` (solar densities) sets the *central-transit* duty
  cycle: the dashed line is the least dense host, the dotted line the densest.
* `duration_range=(eta_lo, eta_hi)` scales that by the allowed duration relative to a
  central transit: `q_lo` is the densest host's central-transit duty cycle times `eta_lo`
  (grazing, high impact parameter), `q_hi` the least dense host's times `eta_hi`
  (companion radius, eccentricity).
* `q_cap` bounds the duty cycles at short periods, where the transit would otherwise
  cover a large part of the orbit (and the search become expensive).
* `q_floor` (optional, default `None`) is the matching lower limit: without it `q_lo` keeps
  falling as `P^(-2/3)` (for the prior shown, about 0.001 at P = 10 d and 0.0002 at 100 d), so the search resolves ever narrower
  boxes. A floor, e.g. `q_floor=0.005`, stops that where such transits are not detectable
  and coarsens the grid accordingly; it must not exceed `q_cap`.
* Every trial frequency gets its own duration range and, for the binned methods, its own
  bin count, straight from these formulas; `res.q_min`, `res.q_max` and `res.nbins` record
  what was searched at each frequency.
* `bins_per_qmin` (default 5) and `max_nbins` (default 500) set the automatic bin count of
  the binned methods.

**White-dwarf hosts.** The density is about 3e5 solar and the companion is often larger than
the star, so set `duration_range` from the radius ratio `k = R_comp / R_wd`: the eclipse
lasts up to about `(1 + k)` central point-transit durations. For giant planets and brown
dwarfs around a 0.6 Msun white dwarf:

```python
prior = DensityPrior(density_range=(1e5, 8e5), duration_range=(2.0, 14.0),
                     q_floor=5e-4, bins_per_qmin=3, max_nbins=6000)
res = bls((t, flux, dflux), p_min=0.1, p_max=16, method="fast",
          config=SearchConfig(density_prior=prior, sign="negative"))
```

The grid then has a step that follows the minimum duration (uniform in `f^(1/3)`), 9-70x
fewer points than a uniform grid resolving the same narrowest box. `power` is maximised
over a different width range at each frequency, so its noise floor drifts slowly with
frequency.

For a star of known density, `DensityPrior.from_rho_star(rho)` (solar units; or a
`(lo, hi)` pair) gives the durations from 0.3 to 1.5 times the central transit, with 3
bins across the shortest one. Set `sign="negative"` to search for dimmings only.
`res.delta_chi2` (`= power * res.chi2_flat`) compares peaks of different stars.

To search the same data repeatedly, `bls_prepare(data, method=..., backend=...)` validates,
weights (and, on the GPU, uploads) it once from a read-only copy; pass the result to `bls`.

The functions below (`multiband_eebls_fast`, `eebls_gpu`, ...) remain available and are
what `bls()` dispatches to.

### CPU (Cython)

```python
import numpy as np
from multiband_bls import build_frequency_grid, multiband_sparse_bls

# bands maps each label to (t, mag, dy) arrays — supply your own light curves
# bands = {"u": (t_u, mag_u, dy_u), "g": ..., "r": ..., "i": ..., "z": ..., "y": ...}

t_all = np.concatenate([b[0] for b in bands.values()])
freqs = build_frequency_grid(t_all, p_min=0.12, p_max=0.28, q_min=0.01)
res = multiband_sparse_bls(bands, freqs, q_max=0.12)

print(res.best_period, res.best_t0, res.best_duration)
print(dict(zip(res.bands, res.best_depth)))  # per-band depths (mag)
```

### GPU (CUDA)
needs cupy to be installed correctly (https://cupy.dev/)

```python
from multiband_bls import multiband_eebls_gpu, gpu_available

if gpu_available():
    res = multiband_eebls_gpu(bands, freqs, nbins=300)
    # same BLSResult; ~13× faster than Cython on a laptop RTX 3050 Ti
```

> **Grid resolution matters.** The transit peak in frequency is narrow
> (`~ q_transit / baseline`). Use `df ≲ 0.5 · q_transit / baseline`; the helper
> `build_frequency_grid` computes this automatically.

## Searching many stars

For thousands of sparse light curves (e.g. a transit search around stars of known
density), build the grid and width tables once and reuse them (`method="fast"`, CPU or
GPU):

```python
from multiband_bls import DensityPrior, SearchConfig, bls, bls_batch, bls_plan, group_by_density

for rho_lo, rho_hi, idx in group_by_density(rho_star, step=1.1):   # solar densities
    cfg = SearchConfig(density_prior=DensityPrior.from_rho_star((rho_lo, rho_hi)),
                       sign="negative")
    plan = bls_plan(baseline=2000.0, p_min=0.3, p_max=15.0, config=cfg,
                    backend="gpu", oversample=2)
    out = bls_batch([lightcurves[i] for i in idx], plan, top_k=30, n_intervals=3)
    out.period, out.delta_chi2, out.duration, out.depth, out.t0, out.n_in  # (n_stars, top_k)

res = bls(lightcurve, plan=plan)          # one star, full periodogram
```

* A plan covers light curves whose baseline is at most `baseline`. Its grid is fixed by
  that value, not by each star.
* `bls_batch` keeps up to `top_k` peaks per star, at least `peak_sep * q_lo / T` apart in
  frequency. `n_intervals` shares them over equal intervals in log period, so that the
  many short-period frequencies do not take every slot. `rank="normalised"` ranks by
  `(sqrt(Δχ²) - median) / MAD`, computed locally, instead of by `Δχ²`.
* GPU periodograms can differ between identical runs at the float32 level. With sparse
  data, neighbouring frequencies often enclose exactly the same points and tie; the pick
  among them may then move by a grid step, which can also change which lower-ranked peaks
  survive the separation cut. The CPU backend is deterministic.
* Each peak carries its window: `start_bin`, `width_bins`, `nbins`, the number of points
  in transit, the depth and the mid-transit time `t0`.
* On a laptop GPU (RTX 3050 Ti), 600 points over 2000 d and 566,000 frequencies take
  about 65 ms per star in a batch with 30 peaks, against 145 ms for a single `bls()` call.

## Public API

### Multiband

| Function | Backend | Purpose |
|---|---|---|
| `multiband_sparse_bls(bands, freqs, q_max, min_points, rescale_errors)` | Cython | unbinned multiband BLS |
| `multiband_eebls(bands, freqs, nbins, q_min, q_max, min_points, rescale_errors)` | Cython | binned multiband BLS |
| `multiband_eebls_fast(bands, freqs, nbins, ..., dlogq, n_threads)` | Cython | prefix-sum + log-spaced widths, multi-threaded |
| `multiband_eebls_gpu(bands, freqs, nbins, ...)` | CUDA | binned multiband BLS, GPU |
| `multiband_eebls_gpu_fast(bands, freqs, nbins, ...)` | CUDA | float32 + warp-shuffle variant |
| `multiband_sparse_bls_reference(...)`, `multiband_eebls_reference(...)` | Python | reference oracle |

The sparse (unbinned) functions have no `q_min`: `min_points` is the only guard
against ultra-narrow boxes. Their default `q_max` is 0.15, versus 0.10 for the
binned functions.

### Single-band

| Function | Backend | Purpose |
|---|---|---|
| `sparse_bls(t, y, dy, freqs, q_max, min_points)` | Cython | unbinned BLS |
| `eebls(t, y, dy, freqs, nbins, q_min, q_max, min_points)` | Cython | binned BLS |
| `eebls_fast(t, y, dy, freqs, nbins, ..., dlogq, n_threads)` | Cython | prefix-sum + log-spaced widths, multi-threaded |
| `eebls_gpu(t, y, dy, freqs, nbins, ...)` | CUDA | binned BLS, GPU |
| `eebls_gpu_fast(t, y, dy, freqs, nbins, ..., dlogq)` | CUDA | float32 + warp-shuffle variant |
| `sparse_bls_reference(...)`, `eebls_reference(...)` | Python | reference oracle |

### Front door and configuration

| Name | Import | Purpose |
|---|---|---|
| `bls(data, frequencies, method=, backend=, config=)` | `multiband_bls` | any search, one or several bands, CPU or GPU |
| `bls_prepare(data, method=, backend=)` | `multiband_bls` | validate/weight/upload once for repeated `bls` calls |
| `SearchConfig(q_min, q_max, nbins, min_points, sign, density_prior)` | `multiband_bls` | search settings shared by grid and search |
| `DensityPrior(density_range, duration_range, q_cap, q_floor, bins_per_qmin, max_nbins)` | `multiband_bls` | period-dependent duration range and grid from a stellar-density range |

### Helpers

| Name | Import | Purpose |
|---|---|---|
| `build_frequency_grid(t, p_min, p_max, q_min, ...)` | `multiband_bls` | build a properly spaced frequency grid |
| `bls_plan(baseline=, p_min=, p_max=, config=, backend=)` | `multiband_bls` | reusable plan of a fast search |
| `bls_batch(lightcurves, plan, top_k=, ...)` | `multiband_bls` | top-K peaks of many stars |
| `group_by_density(rho_star, step=)` | `multiband_bls` | group stars that can share a plan |
| `coadd_bands(bands)` | `multiband_bls` | merge a band dict into a single `(t, y, dy)` tuple |
| `gpu_available()` | `multiband_bls` | returns `True` if a CUDA GPU is detected |
| `BLSResult` | `multiband_bls` | result dataclass (see below) |
| `preprocess(y, dy)` | `multiband_bls.reference` | weight-normalise a light curve |

### BLSResult fields

All entry points return an `BLSResult` dataclass:

| Field | Type | Description |
|---|---|---|
| `frequency` | `ndarray` | trial frequencies (input grid) |
| `power` | `ndarray` | Δχ²/χ²_flat at each frequency |
| `period` | `ndarray` | convenience property: `1 / frequency` |
| `best_frequency` | `float` | frequency of the highest peak |
| `best_period` | `float` | period of the highest peak |
| `best_t0` | `float` | mid-transit epoch at the best period |
| `best_duration` | `float` | transit duration at the best period |
| `best_depth` | `float` or `ndarray` | depth (single-band) or per-band depths array (multiband); NaN for a band not measured at the best solution |
| `best_power` | `float` | peak power value |
| `bands` | `tuple[str, ...]` or `None` | band labels for multiband results |
| `n_bands_used` | `ndarray[int64]` or `None` | multiband: bands contributing to each frequency's best window (0 = no window); `None` from `multiband_eebls_gpu_fast(..., compute_n_bands_used=False)` |
| `band_chi2_red` | `ndarray` or `None` | multiband only: per-band flat-model χ²/dof of the input `dy` |
| `method`, `backend` | `str` or `None` | the search that produced the result (e.g. `"fast"`, `"cpu"`) |
| `q_min`, `q_max` | `ndarray` or `None` | duty-cycle range searched at each frequency |
| `nbins` | `ndarray[int32]` or `None` | binned and fast methods: phase bins at each frequency |
| `widened` | `ndarray[bool]` or `None` | frequencies where an empty width range was widened |
| `chi2_flat`, `delta_chi2` | `float`, `ndarray` | χ² of the constant model, and `power * chi2_flat` |
| `options` | `SearchOptions` or `None` | resolved `sign`, `min_points`, `dlogq`, coarse settings, `rescale_errors`, requested backend and the reason for an automatic CPU fallback |
| `evaluated` | `ndarray[bool]` or `None` | coarse-to-fine searches: which frequencies were evaluated (False = interpolated power); `None` = all |
| `q_bounds(f)` | method | `(q_min, q_max)` searched at the trial frequency nearest to `f` |
| `has_solution` | `bool` (property) | `best_power > 0`; says nothing about significance. If False the `best_*` fields refer to the first trial frequency |

## GPU backend

`eebls_gpu` and `multiband_eebls_gpu` use CuPy `RawKernel`s — one CUDA thread-block
per trial frequency, with shared-memory phase bins. The periodogram runs entirely on
the GPU; the best period's `t0`/duration/depth are recomputed once on the CPU. Returns
the same `BLSResult` as the Cython core.

`eebls_gpu_fast` and `multiband_eebls_gpu_fast` trade float64 → float32 for
additional throughput at the cost of ~single-precision accuracy: phase bins are
converted to prefix sums (each trial window is an O(1) lookup), only a
log-spaced subset of transit widths is evaluated, and the phase fold runs in
float-float (two-float32) arithmetic — several times faster than float64 on
consumer GPUs, at ≤ ~4e-8 phase error for up to 1e6 cycles (median-centred
`max|t|·max(f)`; inputs beyond 1e8 cycles are rejected). The `dlogq` parameter (default 0.3)
controls the log-spacing of transit-width samples; smaller values give denser
coverage at higher compute cost. `min_points` is an exact global in-transit point
count, with the same semantics as `eebls` / `multiband_eebls` and the exact GPU
kernels. Because bins are float32, low-power (sub-peak) periodogram values are less
accurate than the exact kernels'. The best period's parameters (`best_t0`, duration,
depths) are recomputed on the CPU with the exact binned search at that frequency, while
`power`/`best_power` stay the fast kernel's values; with log-spaced widths the two need
not describe exactly the same box. Both multiband GPU kernels fill `n_bands_used`
(at no measurable cost in the exact kernel). In `multiband_eebls_gpu_fast` the count
costs up to ~15% kernel time for sparse light curves with few bands (~1–5% otherwise);
pass `compute_n_bands_used=False` to skip it. Because the fast kernel bins median-centred times and samples log-spaced widths,
its best window, and hence `n_bands_used`, can differ from the CPU's at some
frequencies. We thank
`cuvarbase` by John Hoffman for the tricks that inspired the fast kernels.

> **Note:** all binned entry points (Cython, GPU, and the pure-Python
> references) accept `nbins=None` to auto-select the bin count via
> `auto_nbins(q_min) = clip(round(5 / q_min), 50, 500)`. Below `q_min = 0.01`
> the 500-bin cap gives fewer than 5 bins across the narrowest transit; this
> emits a `UserWarning` — pass an explicit `nbins` to override.

`gpu_available()` returns `True` if a usable CUDA GPU is detected.

## Fast CPU search

`eebls_fast` and `multiband_eebls_fast` run the same search as the `*_gpu_fast`
kernels on the CPU, for machines without a GPU (e.g. CPU clusters). The phase bins
are turned into prefix sums and only the log-spaced widths (`dlogq`, default 0.3)
are evaluated, so a frequency costs `O(N + nbins · n_widths)` instead of the
`O(N + nbins · kma)` of `eebls` / `multiband_eebls`. Unlike the GPU kernels, all sums
are double precision. Times are median-centred before folding (as on the GPU), so with
`dlogq=0` the periodogram equals `eebls` / `multiband_eebls` on median-centred times.
The best period's `t0`/duration/depths are recomputed exactly at that frequency.
`multiband_eebls_fast` does not fill `n_bands_used`.

The whole frequency loop runs without the GIL; `n_threads` (default 1) splits the
frequency grid over that many threads. Folding the points sets a floor on the cost
(~2.5 ns per point per frequency), so the gain over `eebls` / `multiband_eebls` is
largest for wide `q` ranges and many bins.

## Performance

* Cython cores are ~300–400× faster than the pure-Python reference.
* GPU (`multiband_eebls_gpu`) is **~13× faster** than the Cython core on a laptop
  RTX 3050 Ti (4.4 s vs 56 s for a 221k-frequency multiband search); substantially
  more on a datacenter GPU.
* `multiband_eebls_fast` on a 2-band ZTF light curve (2,277 points, 494k
  frequencies, 185 bins, widths 3–27 bins): 6.9 s on one thread and 1.3 s on 8 threads,
  versus 14.7 s for `multiband_eebls` and 0.2 s for `multiband_eebls_gpu_fast` on a
  laptop RTX 3050 Ti.
* Period recovery agrees with `astropy.timeseries.BoxLeastSquares`; SBLS pins the
  frequency more precisely because it places box edges at observed phases rather
  than on a fixed grid.

## References

* A. Panahi & S. Zucker, *Sparse Box-fitting Least Squares*, PASP **133**, 024502
  (2021), arXiv:2103.06193.
* G. Kovács, S. Zucker & T. Mazeh, *A box-fitting algorithm in the detection of
  periodic transits*, A&A **391**, 369 (2002).
* M. Hippke & R. Heller, *Optimized transit detection algorithm to
  search for periodic transits of small planets* (Transit Least Squares), A&A **623**, A39 (2019),
  arXiv:1901.02015 -- period-duration prior used for the density-based search.
* J. VanderPlas & Ž. Ivezić, *Periodograms for Multiband Astronomical Time Series*,
  ApJ **812**, 18 (2015) — multiband shared-shape idea.
* *cuvarbase* — GPU-accelerated variability tools for astronomy,
  https://github.com/johnh2o2/cuvarbase
