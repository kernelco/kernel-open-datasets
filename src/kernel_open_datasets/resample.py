"""Resampling to a common rate."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

SAME_RATE = 1e-4  # relative difference below which a recording is left as it is


def ratio(source: float, target: float) -> Fraction:
    if abs(target / source - 1) < SAME_RATE:
        return Fraction(1)
    return Fraction(target / source).limit_denominator(500)


def resampled_length(n: int, source: float, target: float) -> int:
    r = ratio(source, target)
    return -(-n * r.numerator // r.denominator)


def resample(data: np.ndarray, source: float, target: float) -> np.ndarray:
    """Polyphase resampling along time, with an anti-aliasing filter.

    Each channel's straight-line trend is taken out first and added back afterwards. The filter has
    a small ripple, which would otherwise turn the large constant level into an oscillation.
    """
    r = ratio(source, target)
    if r == 1:
        return data
    n = len(data)
    flat = data.reshape(n, -1).astype(np.float64)
    t = np.arange(n) - (n - 1) / 2
    level, slope = flat.mean(0), t @ flat / (t @ t)
    flat -= level + np.outer(t, slope)
    out = resample_poly(flat, r.numerator, r.denominator, axis=0, padtype="line")
    new_t = np.arange(len(out)) * r.denominator / r.numerator - (n - 1) / 2
    out += level + np.outer(new_t, slope)
    return out.reshape(len(out), *data.shape[1:]).astype(np.float32)
