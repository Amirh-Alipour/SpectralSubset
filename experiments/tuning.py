"""Exploratory nested study on six numeric datasets and a noise sensitivity sweep."""

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from eigenfs import scores, quadratic
from eigenfs.optimization import solve, refine
from datasets import load, prepare
from benchmark import splits


def choose(r, R, k, lam):
    if lam == 0:
        return np.argsort(-r, kind="stable")[:k]
    A, b = quadratic(r, R, k, penalty=lam)
    return refine(A, b, np.argsort(-solve(A, b, k).weights, kind="stable")[:k])[0]


def grid(X, y, train, test):
    a, b = prepare(X, train, test)
    _, I, R, _ = scores(a, y[train])
    for pct in (0.2, 0.5, 0.8):
        for lam in (0, 0.1, 0.3, 1):
            ids = np.sort(choose(I, R, int(np.ceil(pct * a.shape[1])), lam))
            fit = LinearSVC(max_iter=10000, random_state=0).fit(a[:, ids], y[train])
            yield (
                (pct, lam),
                f1_score(
                    y[test], fit.predict(b[:, ids]), average="macro", zero_division=0
                ),
            )


def run():
    rows = []
    for name in ["Ionosphere", "Sonar", "Wisconsin", "Glass", "Iris", "Dermatology"]:
        X, y, g = load(name)
        for fold, tr, te in splits(X, y, g):
            cv = StratifiedKFold(3, shuffle=True, random_state=800 + fold)
            inner = [
                dict(grid(X, y, tr[a], tr[b])) for a, b in cv.split(X.iloc[tr], y[tr])
            ]
            best = max(inner[0], key=lambda key: sum(i[key] for i in inner))
            # Only fixed and preselected settings are reported.
            outer = dict(grid(X, y, tr, te))
            rows.append(
                dict(
                    dataset=name,
                    fold=fold,
                    pct=best[0],
                    penalty=best[1],
                    tuned=outer[best],
                    fixed=outer[0.2, 1],
                    mi=outer[0.2, 0],
                )
            )
    pd.DataFrame(rows).to_csv("results/nested.csv", index=False)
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
        _, I, R, _ = scores(X[:, perm], y)
        for lam in (0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
            j = perm[choose(I, R, 20, lam)]
            rows.append(
                dict(
                    seed=seed,
                    penalty=lam,
                    signal=sum(j < 20),
                    redundant=sum((j >= 20) & (j < 100)),
                    noise=sum(j >= 100),
                )
            )
    pd.DataFrame(rows).to_csv("results/sweep.csv", index=False)


if __name__ == "__main__":
    run()
