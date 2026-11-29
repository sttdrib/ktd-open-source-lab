import numpy as np
import pytest

from marketseq import make_windows


def test_windows_have_expected_shape_and_next_step_alignment():
    features = np.arange(30).reshape(10, 3)
    targets = np.arange(10) * 10
    X, y = make_windows(features, targets, lookback=3)

    assert X.shape == (7, 3, 3)
    assert y.shape == (7,)
    np.testing.assert_array_equal(X[0], features[:3])
    assert y[0] == targets[3]
    np.testing.assert_array_equal(X[-1], features[6:9])
    assert y[-1] == targets[9]


def test_horizon_and_stride_are_applied():
    features = np.arange(20).reshape(10, 2)
    targets = np.arange(10)
    X, y = make_windows(features, targets, lookback=2, horizon=2, stride=2)

    np.testing.assert_array_equal(X[:, 0, 0], [0, 4, 8, 12])
    np.testing.assert_array_equal(y, [3, 5, 7, 9])


def test_multicolumn_targets_are_preserved():
    features = np.arange(12).reshape(6, 2)
    targets = np.column_stack((np.arange(6), np.arange(6) + 100))
    X, y = make_windows(features, targets, lookback=2)

    assert X.shape == (4, 2, 2)
    assert y.shape == (4, 2)
    np.testing.assert_array_equal(y[0], [2, 102])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lookback": 0},
        {"lookback": -1},
        {"lookback": 2, "horizon": 0},
        {"lookback": 2, "stride": 0},
        {"lookback": 2.5},
    ],
)
def test_invalid_window_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        make_windows(np.ones((8, 2)), np.ones(8), **kwargs)


def test_invalid_dimensions_and_lengths_raise():
    with pytest.raises(ValueError, match="2D"):
        make_windows(np.ones(8), np.ones(8), lookback=2)
    with pytest.raises(ValueError, match="same number"):
        make_windows(np.ones((8, 2)), np.ones(7), lookback=2)


def test_too_few_rows_raise():
    with pytest.raises(ValueError, match="not enough rows"):
        make_windows(np.ones((3, 2)), np.ones(3), lookback=3)