"""Isolate the value of spectral initialization on the enumerated instances."""

import pandas as pd
import numpy as np
from eigenfs import quadratic
from eigenfs.optimization import refine


def run():
    rows = []
    d = pd.read_csv("results/exact.csv")
    for _, row in d[d.method == "Linear"].iterrows():
        seed, k = int(row.seed), int(row.k)
        rng = np.random.default_rng(seed)
        r = rng.random(12)
        T = rng.random((12, 12))
        R = (T + T.T) / 2
        np.fill_diagonal(R, 0)
        A, b = quadratic(r, R, k)
        sel = []
        for _ in range(k):
            gain = b + 2 * A[:, sel].sum(1)
            gain[sel] = -np.inf
            sel.append(gain.argmax())
        for name, ids in [
            ("Greedy", sel),
            ("Relevance", np.argsort(-r)[:k]),
            ("Random", rng.choice(12, k, replace=False)),
        ]:
            _, h = refine(A, b, ids)
            rows.append(
                dict(
                    seed=seed,
                    method=name,
                    opt=row.opt,
                    before=h[0],
                    after=h[-1],
                    swaps=len(h) - 1,
                )
            )
    pd.DataFrame(rows).to_csv("results/starts.csv", index=False)


if __name__ == "__main__":
    run()
