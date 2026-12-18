"""Wilkinson worst case. Run: python -m experiments.run_wilkinson"""
from src.matrices import make_wilkinson, make_rhs
from experiments.config import BASE_SEED, WILKINSON_SIZES
from experiments.common import run_system, save

rows = []
for n in WILKINSON_SIZES:
    rows += run_system("wilkinson", make_wilkinson(n), make_rhs(n, BASE_SEED), n, 0)
save(rows, "wilkinson.csv")