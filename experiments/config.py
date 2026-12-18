"""Settings shared by the experiment scripts."""
import numpy as np

BASE_SEED = 2026
DTYPES = (np.float64, np.float32)

# size -> number of trials (the mpmath reference gets slow for large n)
RANDOM_TRIALS = {10: 100, 25: 100, 50: 100, 100: 100, 200: 20}
WILKINSON_SIZES = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
TINY_N, TINY_TRIALS = 50, 20