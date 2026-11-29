# KTD Open Source Lab

Small, tested Python tools for practical machine-learning workflows, starting with time-series and OHLC data.

## First project: marketseq

marketseq provides leakage-conscious building blocks for sequential datasets:
- Sliding-window creation with explicit forecast horizons and strides.
- Chronological train/validation/test partitions.
- Input validation and predictable NumPy shapes.
- No model-framework dependency.

## Quickstart

Python 3.10+ is required.

    python -m pip install -e ".[dev]"
    pytest -q

    import numpy as np
    from marketseq import make_windows, chronological_split

    features = np.arange(60, dtype=np.float32).reshape(20, 3)
    targets = np.arange(20, dtype=np.float32)
    X, y = make_windows(features, targets, lookback=5, horizon=1)

    train, validation, test = chronological_split(len(X))
    X_train, y_train = X[train], y[train]
    X_val, y_val = X[validation], y[validation]
    X_test, y_test = X[test], y[test]

## Alignment convention

For a window beginning at row s, the input is features[s : s + lookback].
The target is targets[s + lookback + horizon - 1]. Thus horizon=1 predicts
the row immediately after the final input row. Future rows are never included
in an input window.

## Development

Install with the dev extra and run pytest -q. See CONTRIBUTING.md.

## Scope

This repository is independent of other repositories under the account.
Initial work is limited to transparent dataset utilities. Trading strategies,
performance claims, and live execution are out of scope.