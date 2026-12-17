from fractions import Fraction
import numpy as np
from src.matrices import make_random, make_wilkinson, make_rhs
from src.reference import reference_solve, reference_solve_exact, to_float64


def test_known_3x3():
    A = np.array([[2., 1., -1.], [-3., -1., 2.], [-2., 1., 2.]])
    b = np.array([8., -11., -3.])
    assert np.allclose(to_float64(reference_solve(A, b)), [2, 3, -1], rtol=0, atol=1e-15)
    assert list(reference_solve_exact(A, b)) == [Fraction(2), Fraction(3), Fraction(-1)]


def test_mpmath_matches_exact():
    for A in (make_random(8, 3), make_wilkinson(30)):
        b = make_rhs(len(A), 3)
        mp_x = to_float64(reference_solve(A, b))
        exact_x = to_float64(reference_solve_exact(A, b))
        assert np.allclose(mp_x, exact_x, rtol=1e-15, atol=0)