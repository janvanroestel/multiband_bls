"""A reusable search plan: everything about a fast search that does not depend on the data.

Building the frequency grid, the per-frequency duration ranges and the width table costs
about as much as a GPU search of one sparse light curve; a plan does it once for all the
stars that share a baseline and a stellar-density range.
"""

from __future__ import annotations

__all__ = ["SearchPlan", "bls_plan"]

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ._common import _check_dlogq
from ._prep import auto_nbins
from ._validate import _check_sign, _validate_search_params
from .config import SearchConfig
from .engine import DurationSpec, RunOptions
from .grids import build_frequency_grid

Array = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class SearchPlan:
    """Frequencies, durations and options of a ``method="fast"`` search (read-only arrays).

    Build one with :func:`bls_plan`; use it with ``bls(data, plan=plan)`` or
    :func:`multiband_bls.bls_batch`. On the GPU the plan keeps its device copies.
    """

    backend: str
    baseline: float
    frequencies: Array
    spec: DurationSpec
    sign: str
    min_points: int
    dlogq: float

    def options(self, n_threads: int = 1, compute_n_bands_used: bool = True) -> RunOptions:
        return RunOptions(min_points=self.min_points,
                          sign=_check_sign(self.sign, "bls_plan"), sign_name=self.sign,
                          dlogq=self.dlogq, n_threads=n_threads,
                          compute_n_bands_used=compute_n_bands_used)

    def _device_frequencies(self) -> Any:
        """The frequency grid on the GPU, uploaded once (the fast searches look it up here)."""
        import cupy as cp

        if "frequencies" not in self.spec._cache:
            self.spec._cache["frequencies"] = cp.asarray(np.array(self.frequencies))
        return self.spec._cache["frequencies"]

    def check_baseline(self, t: Array) -> float:
        """The baseline of ``t``; raise unless it is in ``(0, plan.baseline]``."""
        t = np.asarray(t, dtype=np.float64)
        span = float(t.max() - t.min()) if t.size else 0.0
        if not 0.0 < span <= self.baseline * (1.0 + 1e-9):
            raise ValueError(
                f"light-curve baseline {span:.6g} d is outside (0, {self.baseline:.6g}] d "
                "covered by the plan's frequency grid.")
        return span


def bls_plan(
    *,
    baseline: float,
    p_min: float | None = None,
    p_max: float | None = None,
    frequencies: Array | None = None,
    config: SearchConfig | None = None,
    backend: Literal["cpu", "gpu"] = "cpu",
    oversample: float = 3.0,
    dlogq: float = 0.3,
) -> SearchPlan:
    """Plan a fast search of light curves with baselines up to ``baseline`` days.

    Give either ``p_min`` and ``p_max`` (the grid is then built as :func:`multiband_bls.bls`
    builds it for that baseline) or strictly ascending ``frequencies`` (1/day). ``config``
    holds the durations (usually a :class:`DensityPrior`), ``sign`` and ``min_points``.
    ``backend`` is fixed: a plan never falls back from the GPU to the CPU.
    """
    cfg = SearchConfig() if config is None else config
    if backend not in ("cpu", "gpu"):
        raise ValueError(f"backend must be 'cpu' or 'gpu', got {backend!r}.")
    if not (np.isfinite(baseline) and baseline > 0.0):
        raise ValueError(f"baseline must be finite and > 0, got {baseline!r}.")
    _check_sign(cfg.sign, "bls_plan")
    dlogq = _check_dlogq(dlogq, "bls_plan")
    prior = cfg.density_prior
    q_min, q_max = cfg.resolve_q("fast")
    if frequencies is None:
        if p_min is None or p_max is None:
            raise ValueError("Give frequencies, or both p_min and p_max.")
        span = np.array([0.0, float(baseline)])
        grid = (prior.grid(span, p_min, p_max, oversample) if prior is not None
                else build_frequency_grid(span, p_min=p_min, p_max=p_max,
                                          oversample=oversample, q_min=q_min))
    else:
        if p_min is not None or p_max is not None:
            raise ValueError("Give either frequencies or p_min/p_max, not both.")
        grid = np.asarray(frequencies)
    freqs, min_points, nbins = _validate_search_params(
        grid, prior.q_cap if prior is not None else q_max, cfg.min_points,
        q_min=None if prior is not None else q_min, nbins=cfg.nbins)
    freqs = np.array(freqs, dtype=np.float64)  # the plan's own copy
    if np.any(np.diff(freqs) <= 0.0):
        raise ValueError("bls_plan needs strictly ascending frequencies.")
    if prior is not None:
        spec = prior.spec(freqs, binned=True, nbins=nbins)
    else:
        spec = DurationSpec.fixed(freqs.size, q_min, q_max,
                                  auto_nbins(q_min) if nbins is None else nbins)
    for a in (freqs, spec.q_min, spec.q_max, spec.widened, spec.nbins, spec.kmi, spec.kma):
        assert a is not None
        a.flags.writeable = False
    spec.width_table(dlogq)  # built here, not on the first search
    return SearchPlan(backend, float(baseline), freqs, spec, cfg.sign, min_points, dlogq)
