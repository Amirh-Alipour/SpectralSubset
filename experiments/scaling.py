from time import perf_counter
import tracemalloc
import numpy as np
import pandas as pd
from eigenfs.operator import squared_corr


def run():
    rows = []
    for n in [250, 500, 1000, 2500, 5000, 10000, 20000]:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(80, n))
        v = rng.normal(size=n)
        tracemalloc.start()
        op = squared_corr(X)
        times = []
        for _ in range(7):
            t = perf_counter()
            z = op @ v
            times.append(perf_counter() - t)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        err = np.nan
        if n <= 1000:
            err = np.max(abs(z - (np.corrcoef(X.T) ** 2 - np.eye(n)) @ v))
        rows.append(
            dict(
                n=n,
                peak_MB=peak / 1e6,
                dense_MB=8 * n * n / 1e6,
                ms=1000 * np.median(times),
                error=err,
            )
        )
    pd.DataFrame(rows).to_csv("results/scaling.csv", index=False)


if __name__ == "__main__":
    run()
