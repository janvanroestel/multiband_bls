"""Top-K peak selection on a stack of periodograms, with numpy or CuPy (``xp``).

Selection is one greedy loop per star: take the best remaining frequency among the
log-period intervals that still have quota, then remove every frequency within
``peak_sep * max(q_lo(f_i), q_lo(f_j)) / T`` of it. All stars of a stack share the
frequency grid and ``q_lo`` and are processed together.
"""

from __future__ import annotations

__all__ = ["normalise_power", "select_peaks"]

from typing import Any

import numpy as np


def normalise_power(xp: Any, delta_chi2: Any, block_size: int) -> Any:
    """``(sqrt(delta_chi2) - median) / (1.48 MAD)`` with local median and MAD.

    ``delta_chi2`` is ``(n_stars, nf)``. Median and MAD are computed in consecutive blocks
    of ``block_size`` frequencies (a short last block joins the previous one) and linearly
    interpolated between block centres, held constant beyond the outer ones. Where the MAD
    is zero the score is 0.
    """
    n_stars, nf = delta_chi2.shape
    amp = xp.sqrt(xp.maximum(delta_chi2, 0.0))
    n_blocks = max(1, nf // block_size)
    head = (n_blocks - 1) * block_size  # full blocks; the rest is the last one
    med, mad = [], []
    centres: list[float] = []
    if head:
        full = amp[:, :head].reshape(n_stars, n_blocks - 1, block_size)
        m = xp.median(full, axis=2)
        med.append(m)
        mad.append(xp.median(xp.abs(full - m[:, :, None]), axis=2))
        centres.extend((np.arange(n_blocks - 1) + 0.5) * block_size - 0.5)
    last = amp[:, head:]
    m = xp.median(last, axis=1)
    med.append(m[:, None])
    mad.append(xp.median(xp.abs(last - m[:, None]), axis=1)[:, None])
    centres.append(0.5 * (head + nf - 1))
    med_b, mad_b = xp.concatenate(med, axis=1), xp.concatenate(mad, axis=1)

    pos = np.arange(nf, dtype=np.float64)
    c = np.asarray(centres, dtype=np.float64)
    right = np.clip(np.searchsorted(c, pos), 0, c.size - 1)
    left = np.maximum(right - 1, 0)
    span = c[right] - c[left]
    frac = np.clip((pos - c[left]) / np.where(span > 0.0, span, 1.0), 0.0, 1.0)
    left_x, right_x, w = xp.asarray(left), xp.asarray(right), xp.asarray(frac)
    median = med_b[:, left_x] * (1.0 - w) + med_b[:, right_x] * w
    scale = 1.48 * (mad_b[:, left_x] * (1.0 - w) + mad_b[:, right_x] * w)
    return xp.where(scale > 0.0, (amp - median) / xp.where(scale > 0.0, scale, 1.0), 0.0)


def select_peaks(
    xp: Any,
    score: Any,
    power: Any,
    freqs: np.ndarray,
    q_lo: np.ndarray,
    baselines: np.ndarray,
    top_k: int,
    peak_sep: float,
    n_intervals: int,
) -> np.ndarray:
    """Indices ``(n_stars, top_k)`` of the selected peaks, -1 in unused slots.

    ``score`` and ``power`` are ``(n_stars, nf)`` arrays of ``xp``; ``score`` is
    overwritten. ``freqs`` (ascending) and ``q_lo`` are host arrays. Only frequencies with
    ``power > 0`` are candidates; ties go to the lower frequency. Intervals are equal in
    log period and their quotas sum to ``top_k``.
    """
    n_stars, nf = score.shape
    out = np.full((n_stars, top_k), -1, dtype=np.int64)
    score = xp.where(xp.isfinite(score) & (power > 0.0), score, -xp.inf)

    log_f = np.log(freqs)
    width = (log_f[-1] - log_f[0]) / n_intervals
    interval = (np.zeros(nf, dtype=np.int64) if width == 0.0 else
                np.minimum(((log_f - log_f[0]) / width).astype(np.int64), n_intervals - 1))
    quota = np.full(n_intervals, top_k // n_intervals)
    quota[: top_k % n_intervals] += 1
    used = np.zeros((n_stars, n_intervals), dtype=np.int64)

    # the widest suppression radius bounds the index window around a pick
    reach = peak_sep * float(q_lo.max()) / float(baselines.min())
    index = np.arange(nf)
    before = int(np.max(index - np.searchsorted(freqs, freqs - reach, side="left")))
    after = int(np.max(np.searchsorted(freqs, freqs + reach, side="right") - 1 - index))
    offsets = xp.asarray(np.arange(-before, after + 1))
    f_x, q_x = xp.asarray(freqs), xp.asarray(q_lo)
    radius = xp.asarray(peak_sep / baselines)
    rows = xp.arange(n_stars)
    interval_x = xp.asarray(interval)

    for k in range(top_k):
        best = xp.argmax(score, axis=1)
        value = score[rows, best]
        found = np.asarray(_host(value)) > -np.inf
        if not found.any():
            break
        picked = np.asarray(_host(best))
        out[found, k] = picked[found]
        near = xp.clip(best[:, None] + offsets[None, :], 0, nf - 1)
        close = (xp.abs(f_x[near] - f_x[best][:, None])
                 < radius[:, None] * xp.maximum(q_x[near], q_x[best][:, None]))
        star = xp.broadcast_to(rows[:, None], near.shape)
        score[star, near] = xp.where(close, -xp.inf, score[star, near])
        score[rows, best] = -xp.inf  # also with a zero radius
        stars = np.flatnonzero(found)
        which = interval[picked[stars]]
        used[stars, which] += 1
        for j in np.unique(which):  # close intervals whose quota is now used up
            full = stars[(which == j) & (used[stars, j] == quota[j])]
            if full.size:
                full_x = xp.asarray(full)
                score[full_x] = xp.where(interval_x[None, :] == int(j), -xp.inf, score[full_x])
    return out


def _host(a: Any) -> np.ndarray:
    return a.get() if hasattr(a, "get") else a  # type: ignore[no-any-return]
