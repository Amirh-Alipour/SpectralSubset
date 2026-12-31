"""New seeds and dimension. Exact values by independent vectorized enumeration."""

from itertools import combinations
import numpy as np
import pandas as pd
from eigenfs import quadratic
from eigenfs.optimization import refine, multistart


def run():
    n = 14
    candidates = {k: np.array(list(combinations(range(n), k))) for k in range(3, 7)}
    rows = []
    for seed in range(10000, 10500):
        rng = np.random.default_rng(seed)
        k = 3 + (seed % 4)
        r = rng.random(n)
        T = rng.random((n, n))
        R = (T + T.T) / 2
        np.fill_diagonal(R, 0)
        I = candidates[k]
        values = r[I].sum(1) - R[I[:, :, None], I[:, None, :]].sum((1, 2)) / (k - 1)
        _, trials, solutions = multistart(r, R, k)
        A, b = quadratic(r, R, k)
        v = {s: h[-1] for s, (_, h) in trials.items()}
        random = [
            refine(A, b, rng.choice(n, k, replace=False))[1][-1] for _ in range(4)
        ]
        opt = values.max()
        assert (
            max(v.values()) <= opt + 1e-9
            and min(s.upper for s in solutions.values()) >= opt - 1e-9
        )
        cheap = max(v["greedy"], v["relevance"])
        rows.append(
            dict(
                seed=seed,
                k=k,
                opt=opt,
                **v,
                cheap=cheap,
                random4=max(random),
                mixed=max(cheap, *random[:2]),
                multi=max(v.values()),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv("results/holdout.csv", index=False)
    for m in df.columns[3:]:
        print(m, ((df.opt - df[m]).abs() < 1e-8).sum(), (df.opt - df[m]).mean())
    print("strict improvement", sum(df.multi - df.cheap > 1e-8))


if __name__ == "__main__":
    run()
