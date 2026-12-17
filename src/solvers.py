import numpy as np


class NoPivotError(ArithmeticError):
    """Raised when elimination hits an exact zero pivot."""


def no_pivot(A, b, dtype=np.float64):
    A = np.array(A, dtype=dtype)
    b = np.array(b, dtype=dtype)
    n = len(b)
    amax0 = np.abs(A).max()
    gmax = amax0
    for p in range(n - 1):
        if A[p, p] == 0:
            raise NoPivotError(f"zero pivot at step {p}")
        s = A[p + 1:, p] / A[p, p]
        A[p + 1:, p + 1:] -= np.outer(s, A[p, p + 1:])
        b[p + 1:] -= s * b[p]
        A[p + 1:, p] = 0
        gmax = max(gmax, np.abs(A[p + 1:, p + 1:]).max())
    if A[n - 1, n - 1] == 0:
        raise NoPivotError(f"zero pivot at step {n - 1}")
    x = np.zeros(n, dtype=dtype)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - A[r, r + 1:] @ x[r + 1:]) / A[r, r]
    return x, float(gmax / amax0)

def partial_pivot(A, b, dtype=np.float64):
    A = np.array(A, dtype=dtype)
    b = np.array(b, dtype=dtype)
    n = len(b)
    amax0 = np.abs(A).max()
    gmax = amax0
    for p in range(n - 1):
        e = p + int(np.argmax(np.abs(A[p:, p])))
        if e != p
            A[[p, e], :] = A[[e, p], :]
            b[[p, e]] = b[[e, p]]
        if A[p, p] == 0:
            raise NoPivotError(f"zero pivot at step {p}")
        s = A[p + 1:, p] / A[p, p]
        A[p + 1:, p + 1:] -= np.outer(s, A[p, p + 1:])
        b[p + 1:] -= s * b[p]
        A[p + 1:, p] = 0
        gmax = max(gmax, np.abs(A[p + 1:, p + 1:]).max())
    if A[n - 1, n - 1] == 0:
        raise NoPivotError(f"zero pivot at step {n - 1}")
    x = np.zeros(n, dtype=dtype)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - A[r, r + 1:] @ x[r + 1:]) / A[r, r]
    return x, float(gmax / amax0)

def complete_pivot(A, b, dtype=np.float64):
    A = np.array(A, dtype=dtype)
    b = np.array(b, dtype=dtype)
    n = len(b)
    col = np.arange(n)
    amax0 = np.abs(A).max()
    gmax = amax0
    for p in range(n - 1):
        sub = np.abs(A[p:, p:])
        e, m = np.unravel_index(int(np.argmax(sub)), sub.shape)
        e += p
        m += p
        if e != p
            A[[p, e], :] = A[[e, p], :]
            b[[p, e]] = b[[e, p]]
        if m != p
            A[: [p, m]] = A[: [m, p]]
            col[[p, m]] = col[[m, p]]
        if A[p, p] == 0:
            raise NoPivotError(f"zero pivot at step {p}")
        s = A[p + 1:, p] / A[p, p]
        A[p + 1:, p + 1:] -= np.outer(s, A[p, p + 1:])
        b[p + 1:] -= s * b[p]
        A[p + 1:, p] = 0
        gmax = max(gmax, np.abs(A[p + 1:, p + 1:]).max())
    if A[n - 1, n - 1] == 0:
        raise NoPivotError(f"zero pivot at step {n - 1}")
    x = np.zeros(n, dtype=dtype)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - A[r, r + 1:] @ x[r + 1:]) / A[r, r]
    y = np.zeros(n, dtype=dtype)
    y[col] = x
    return x, float(gmax / amax0)
        
