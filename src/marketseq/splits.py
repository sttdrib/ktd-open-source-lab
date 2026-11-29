"""Chronological dataset partitioning helpers."""

from __future__ import annotations

from typing import NamedTuple


class ChronologicalSplit(NamedTuple):
    """Non-overlapping slices for train, validation, and test samples."""

    train: slice
    validation: slice
    test: slice


def chronological_split(
    n_samples: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> ChronologicalSplit:
    """Return contiguous train/validation/test slices in time order.

    Fractions apply to the total sample count. Any rounding remainder is
    assigned to test. No shuffling or overlap is introduced.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise ValueError("n_samples must be an integer")
    if n_samples < 3:
        raise ValueError("n_samples must be at least 3")

    for name, value in (
        ("train_fraction", train_fraction),
        ("validation_fraction", validation_fraction),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be between 0 and 1")

    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train_fraction + validation_fraction must be less than 1")

    train_end = int(n_samples * train_fraction)
    validation_end = train_end + int(n_samples * validation_fraction)
    if train_end < 1 or validation_end <= train_end or validation_end >= n_samples:
        raise ValueError("fractions must leave at least one sample in each partition")

    return ChronologicalSplit(
        train=slice(0, train_end),
        validation=slice(train_end, validation_end),
        test=slice(validation_end, n_samples),
    )