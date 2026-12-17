import numpy as np
from src.metrics import residual, forward_error, cond_inf, matrix_inf_norm


def test_exact_solution_has_zero_error():
    A = np.array([[2., 0.], [0., 4.]])
    x = np.array([1., 1.])
    assert residual(A, x, A @ x) == 0
    assert forward_error(x, x) == 0


def test_known_values():
    A = np.array([[1., -2.], [3., 4.]])
    assert matrix_inf_norm(A) == 7
    assert forward_error([1.5, 1.0], [1.0, 1.0]) == 0.5
    # b - Ax = [1, 0], ||A|| = 1, ||x|| = 2
    assert residual(np.eye(2), [2.0, 2.0], np.array([3.0, 2.0])) == 0.5
    assert cond_inf(np.diag([1.0, 10.0])) == 10