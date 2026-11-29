"""Sliding-window construction for ordered time-series data."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def make_windows(
    features: ArrayLike,
    targets: ArrayLike,
    lookback: int,
    horizon: int = 1,
    stride: int = 1,
) -> tuple[NDArray, NDArray]:
    """Build chronological input windows and aligned future targets.

    A window beginning at start contains features[start:start + lookback].
    Its target is targets[start + lookback + horizon - 1].

    Args:
        features: Array shaped (rows, feature_count).
        targets: Array with time as its first dimension; one or two dimensions.
        lookback: Number of consecutive rows in each input window.
        horizon: Steps after the final input row to predict.
        stride: Number of rows to move between window starts.

    Returns:
        X shaped (samples, lookback, feature_count), and aligned y.

    Raises:
        ValueError: If dimensions, lengths, parameters, or row count are invalid.
    """
    x = np.asarray(features)
    y = np.asarray(targets)

    if x.ndim != 2:
        raise ValueError("features must be a 2D array: (rows, feature_count)")
    if y.ndim not in (1, 2):
        raise ValueError("targets must be a 1D or 2D array")
    if x.shape[0] != y.shape[0]:
        raise ValueError("features and targets must have the same number of rows")

    for name, value in (("lookback", lookback), ("horizon", horizon), ("stride", stride)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero")

    last_start = x.shape[0] - lookback - horizon
    if last_start < 0:
        raise ValueError("not enough rows: need at least lookback + horizon rows")

    starts = np.arange(0, last_start + 1, stride, dtype=np.intp)
    offsets = np.arange(lookback, dtype=np.intp)
    window_indices = starts[:, None] + offsets[None, :]
    target_indices = starts + lookback + horizon - 1

    return x[window_indices], y[target_indices]