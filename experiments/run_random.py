"""Random and tiny-pivot matrices. Run: python -m experiments.run_random"""
from src.matrices import make_random, make_tiny_pivot, make_rhs, derive_seed
from experiments.config import BASE_SEED, RANDOM_TRIALS, TINY_N, TINY_TRIALS
from experiments.common import run_system, save

rows = []
for n, trials in RANDOM_TRIALS.items():
    print(f"random n={n} ({trials} trials)", flush=True)
    for t in range(trials):
        s = derive_seed(BASE_SEED, n, t)
        rows += run_system("random", make_random(n, s), make_rhs(n, s), n, t)
    save(rows, "random.csv")  # save after each size, so a long run isn't lost

for t in range(TINY_TRIALS):
    s = derive_seed(BASE_SEED, TINY_N, 1000 + t)
    rows += run_system("tiny-pivot", make_tiny_pivot(TINY_N, s), make_rhs(TINY_N, s), TINY_N, t)
save(rows, "random.csv")