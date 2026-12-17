import numpy as np
from src.matrices import make_random, make_wilkinson, make_tiny_pivot, make_rhs, derive_seed
from src.solvers import no_pivot


def test_wilkinson_structure():
    expected = np.array([[1, 0, 0, 1],
                         [-1, 1, 0, 1],
                         [-1, -1, 1, 1],
                         [-1, -1, -1, 1]], dtype=float)
    assert np.array_equal(make_wilkinson(4), expected)


def test_wilkinson_growth():
    # Partial pivoting never swaps here (all ties), so no_pivot sees the same growth.
    for n in (4, 10, 20):
        _, growth = no_pivot(make_wilkinson(n), np.ones(n))
        assert growth == 2 ** (n - 1)


def test_seeds_are_reproducible():
    s = derive_seed(2026, 10, 0)
    assert s == derive_seed(2026, 10, 0)
    assert s != derive_seed(2026, 10, 1)
    assert np.array_equal(make_random(10, s), make_random(10, s))
    assert np.array_equal(make_rhs(10, s), make_rhs(10, s))


def test_tiny_pivot():
    A = make_tiny_pivot(5, seed=1)
    assert A[0, 0] == 1e-10
    assert np.array_equal(A[1:], make_random(5, 1)[1:])