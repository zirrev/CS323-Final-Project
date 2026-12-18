import numpy as np
import pytest
import scipy.linalg

from src.solvers import no_pivot, partial_pivot, complete_pivot, NoPivotError
from src.matrices import make_random, make_wilkinson, make_rhs

ALL = [no_pivot, partial_pivot, complete_pivot]
PIVOTING = [partial_pivot, complete_pivot]


@pytest.mark.parametrize("solve", ALL)
@pytest.mark.parametrize("n", [3, 8, 20])
def test_matches_scipy_on_random(solve, n):
    A, b = make_random(n, seed=n), make_rhs(n, seed=n)
    x, _ = solve(A, b)
    assert np.allclose(x, scipy.linalg.solve(A, b), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("solve", ALL)
def test_known_3x3(solve):
    A = np.array([[2., 1., -1.], [-3., -1., 2.], [-2., 1., 2.]])
    b = np.array([8., -11., -3.])
    x, _ = solve(A, b)
    assert np.allclose(x, [2, 3, -1])


@pytest.mark.parametrize("solve", ALL)
def test_dtype_is_kept(solve):
    A, b = make_random(10, 1), make_rhs(10, 1)
    for dt in (np.float32, np.float64):
        x, _ = solve(A, b, dt)
        assert x.dtype == dt


@pytest.mark.parametrize("solve", ALL)
def test_inputs_not_modified(solve):
    A, b = make_random(6, 2), make_rhs(6, 2)
    A0, b0 = A.copy(), b.copy()
    solve(A, b)
    assert np.array_equal(A, A0) and np.array_equal(b, b0)


def test_zero_pivot_needs_pivoting():
    A = np.array([[0., 1.], [1., 0.]])
    b = np.array([2., 3.])
    with pytest.raises(NoPivotError):
        no_pivot(A, b)
    for solve in PIVOTING:
        assert np.allclose(solve(A, b)[0], [3, 2])


def test_complete_pivoting_undoes_column_swaps():
    # the largest entry sits off the diagonal, so columns must be swapped and unswapped
    A = np.array([[1., 2., 3.], [4., 5., 60.], [7., 8., 9.]])
    b = np.array([1., 2., 3.])
    assert np.allclose(complete_pivot(A, b)[0], scipy.linalg.solve(A, b))


@pytest.mark.parametrize("n", [4, 10, 20, 30])
def test_wilkinson_growth(n):
    A, b = make_wilkinson(n), make_rhs(n, 0)
    assert partial_pivot(A, b)[1] == 2.0 ** (n - 1)
    assert no_pivot(A, b)[1] == 2.0 ** (n - 1)
    assert complete_pivot(A, b)[1] < 3  # complete pivoting keeps growth tiny


def test_growth_at_least_one():
    A, b = make_random(15, 5), make_rhs(15, 5)
    for solve in ALL:
        assert solve(A, b)[1] >= 1.0