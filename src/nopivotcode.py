import numpy as num

class nopivoterror(ArithmeticError):
    pass
def no_pivot(A, b, dtype=n.float64):
    A = num.array(A, dtype=dtype)  
    b = num.array(b, dtype=dtype)
    n = len(b)
    amax0 = num.abs(A).max() 
    gmax = amax0
    for p in range(n - 1):
        if A[p, p] == 0:
            raise nopivoterror(f"zero pivot at step {p}")
        s = A[p + 1:, p] / A[p, p]
        A[p + 1:, p + 1:] -= num.outer(s, A[p, p + 1:])
        b[p + 1:] -= s * b[p]
        A[p+ 1:, p] = 0
        gmax = max(gmax, num.abs(A[p + 1:, p + 1:]).max())
    if A[n - 1, n - 1] == 0:
        raise nopivoterror(f"zero pivot at step {n - 1}")
    x = num.zeros(n, dtype=dtype)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - A[r, r + 1:] @ x[r + 1:]) / A[r, r]

    return x, float(gmax / amax0)
