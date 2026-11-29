import pytest

from marketseq import chronological_split


def test_split_is_ordered_contiguous_and_covers_all_samples():
    split = chronological_split(100)
    assert split.train == slice(0, 70)
    assert split.validation == slice(70, 85)
    assert split.test == slice(85, 100)


def test_rounding_remainder_goes_to_test():
    split = chronological_split(11, 0.6, 0.2)
    assert len(range(*split.train.indices(11))) == 6
    assert len(range(*split.validation.indices(11))) == 2
    assert len(range(*split.test.indices(11))) == 3


@pytest.mark.parametrize(
    "args",
    [
        (2,),
        (10, 0.0, 0.2),
        (10, 0.7, 0.3),
        (10, 0.1, 0.1),
        (10.5,),
    ],
)
def test_invalid_split_arguments_raise(args):
    with pytest.raises(ValueError):
        chronological_split(*args)