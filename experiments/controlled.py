"""Paired optimization diagnostics and recovery of known signals."""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from eigenfs import scores, quadratic
from eigenfs.optimization import exact, solve, refine, envelope


def small():
    rows = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        n = 12
        k = 2 + seed % 4
        r = rng.random(n)
        T = rng.random((n, n))
        R = (T + T.T) / 2
        np.fill_diagonal(R, 0)
        A, b = quadratic(r, R, k)
        idx, opt = exact(A, b, k)
        alpha, sol, trace = envelope(r, R, k)
        for name, t, method in [
            ("Diagonal", 1, "secular"),
            ("Power", 1, "power"),
            ("Linear", 0, "secular"),
            ("Envelope", alpha, "secular"),
        ]:
            H, g = quadratic(r, R, k, lift=t)
            s = sol if name == "Envelope" else solve(H, g, k, method, seed=seed)
            w = s.weights
            raw = np.argsort(-w, kind="stable")[:k]
            ids, h = refine(A, b, raw)
            assert h[-1] <= opt + 1e-9
            if s.upper is not None:
                assert opt <= s.upper + 1e-9
            rows.append(
                dict(
                    seed=seed,
                    k=k,
                    method=name,
                    alpha=t,
                    opt=opt,
                    relaxed=s.value,
                    before=h[0],
                    after=h[-1],
                    residual=s.residual,
                    iterations=s.iterations,
                    feasible=max(abs(w.sum() - k), abs(w @ w - k)),
                    swaps=len(h) - 1,
                )
            )
    pd.DataFrame(rows).to_csv("results/exact.csv", index=False)


def synthetic():
    rows = []
    for seed in range(20):
        X, y = make_classification(
            n_samples=2000,
            n_features=500,
            n_informative=20,
            n_redundant=80,
            shuffle=False,
            random_state=seed,
        )
        perm = np.random.default_rng(seed).permutation(500)
        F, I, R, P = scores(X[:, perm], y)
        for name, r, t in [
            ("Linear", I, 0),
            ("Diagonal", I, 1),
            ("Fisher", F, 0),
            ("MI", I, 0),
            ("Random", I, 0),
        ]:
            A, b = quadratic(r, R, 20, lift=t)
            if name == "Random":
                ids = np.arange(20)
            elif name in ("MI", "Fisher"):
                ids = np.argsort(-r)[:20]
            else:
                ids, _ = refine(A, b, np.argsort(-solve(A, b, 20).weights)[:20])
            j = perm[ids]
            rows.append(
                dict(
                    seed=seed,
                    method=name,
                    signal=sum(j < 20),
                    redundant=sum((j >= 20) & (j < 100)),
                    noise=sum(j >= 100),
                )
            )
    pd.DataFrame(rows).to_csv("results/synthetic.csv", index=False)


if __name__ == "__main__":
    small()
    synthetic()
