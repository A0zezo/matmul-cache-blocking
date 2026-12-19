import numpy as np
import pytest

from matmul import blocked, naive, plain_dot


def test_naive_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 5))
    b = rng.normal(size=(5, 4))
    assert np.allclose(naive(a, b), a @ b)


def test_blocked_matches_numpy_for_many_block_sizes():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(37, 23))
    b = rng.normal(size=(23, 19))
    reference = a @ b
    for block in (1, 2, 8, 16, 32, 64):
        assert np.allclose(blocked(a, b, block), reference)


def test_block_larger_than_the_matrix():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(4, 3))
    b = rng.normal(size=(3, 5))
    assert np.allclose(blocked(a, b, 1000), a @ b)


def test_zero_entries_are_skipped_but_still_correct():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([[3.0, 4.0], [5.0, 6.0]])
    assert np.allclose(naive(a, b), a @ b)


def test_identity_and_empty_shapes():
    identity = np.eye(3)
    a = np.arange(9, dtype=float).reshape(3, 3)
    assert np.allclose(blocked(a, identity, 2), a)
    assert plain_dot(np.zeros((0, 3)), np.zeros((3, 2))).shape == (0, 2)


def test_validation():
    with pytest.raises(ValueError):
        naive(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        plain_dot(np.ones(3), np.ones(3))
    with pytest.raises(ValueError):
        blocked(np.ones((2, 3)), np.ones((3, 2)), block=0)
