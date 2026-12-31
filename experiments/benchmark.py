"""Matched train/test splits. No model selection on the outer test folds."""

from time import perf_counter
from math import ceil
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.metrics.pairwise import manhattan_distances
from eigenfs import scores, quadratic
from eigenfs.optimization import solve, refine
from datasets import load, prepare, spec


def top(v, k):
    return np.argsort(-v, kind="stable")[:k]


def relief(X, y, seed):
    # Sampled multiclass ReliefF, up to 5 nearest neighbors per class.
    Z = (X - X.min(0)) / np.where(np.ptp(X, axis=0) > 0, np.ptp(X, axis=0), 1)
    anchors = np.random.default_rng(seed).choice(len(y), min(64, len(y)), replace=False)
    D = manhattan_distances(Z[anchors], Z)
    w = np.zeros(X.shape[1])
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    for d, i in zip(D, anchors):
        for g in groups:
            candidates = g[g != i]
            if not len(candidates):
                continue
            idx = candidates[top(-d[candidates], 5)]
            weight = -1 if y[g[0]] == y[i] else len(g) / (y != y[i]).sum()
            w += weight * np.abs(Z[idx] - Z[i]).mean(0)
    return w


def selectors(X, y, k, seed):
    n = X.shape[1]
    yield "All", np.arange(n), {}
    yield "Random", np.random.default_rng(seed).choice(n, k, replace=False), {}
    t = perf_counter()
    F, I, R, P = scores(X, y)
    ts = perf_counter() - t
    yield "Fisher", top(F, k), {}
    yield "MI", top(I, k), {}
    ids = []
    for _ in range(k):
        gain = I - R[:, ids].mean(1) if ids else I.copy()
        gain[ids] = -np.inf
        ids.append(gain.argmax())
    yield "mRMR", np.array(ids), {}
    yield "ReliefF", top(relief(X, y, seed), k), {}
    from sklearn.multiclass import OneVsRestClassifier

    l1 = OneVsRestClassifier(
        LogisticRegression(
            l1_ratio=1.0, solver="liblinear", max_iter=500, random_state=seed
        )
    ).fit(X, y)
    yield "L1", top(np.abs(np.vstack([e.coef_ for e in l1.estimators_])).sum(0), k), {}
    rfe = RFE(
        DecisionTreeClassifier(random_state=seed), n_features_to_select=k, step=0.25
    ).fit(X, y)
    yield "RFE", rfe.get_support(indices=True), {}
    for name, r, C, alpha, solver in [
        ("Diagonal", I, R, 1, "secular"),
        ("Linear", I, R, 0, "secular"),
        ("Power", I, R, 1, "power"),
        ("Hybrid", (I + F) / 2, R, 0, "secular"),
        ("FisherNMI", F, R, 0, "secular"),
        ("Pearson", I, P, 0, "secular"),
    ]:
        t = perf_counter()
        A, b = quadratic(r, C, k, lift=alpha)
        sol = solve(A, b, k, solver, seed=seed)
        raw = top(sol.weights, k)
        split = perf_counter()
        ids, h = refine(A, b, raw)
        end = perf_counter()
        v = np.sort(sol.weights)[::-1]
        stats = dict(
            relaxed=sol.value,
            residual=sol.residual,
            iterations=sol.iterations,
            margin=v[k - 1] - v[k],
            score_ms=ts * 1000,
            solve_ms=(split - t) * 1000,
        )
        if name in ("Diagonal", "Linear", "Power"):
            yield name, raw, dict(stats, value=h[0], swaps=0, swap_ms=0.0)
        yield (
            name + "Swap",
            ids,
            dict(stats, value=h[-1], swaps=len(h) - 1, swap_ms=(end - split) * 1000),
        )


def splits(X, y, g):
    for rep in range(5):
        cv = (StratifiedKFold if g is None else StratifiedGroupKFold)(
            2, shuffle=True, random_state=4003 + rep
        )
        for side, (train, test) in enumerate(cv.split(X, y, g)):
            if g is not None:
                assert set(g[train]).isdisjoint(g[test])
            yield rep * 2 + side, train, test


def run(name):
    X, y, g = load(name)
    n = X.shape[1]
    k = ceil(0.2 * n)
    rows = []
    for fold, train, test in splits(X, y, g):
        a, b = prepare(X, train, test)
        seed = 100 + fold
        for method, idx, stats in selectors(a, y[train], k, seed):
            for model, clf in [
                ("SVM", LinearSVC(dual="auto", max_iter=10000, random_state=seed)),
                ("Tree", DecisionTreeClassifier(random_state=seed)),
            ]:
                ids = np.sort(idx)
                pred = clf.fit(a[:, ids], y[train]).predict(b[:, ids])
                rows.append(
                    dict(
                        dataset=name,
                        m=len(y),
                        n=n,
                        classes=len(set(y)),
                        fold=fold,
                        train=len(train),
                        model=model,
                        method=method,
                        k=len(ids),
                        features=" ".join(map(str, ids)),
                        accuracy=accuracy_score(y[test], pred),
                        macro_f1=f1_score(
                            y[test], pred, average="macro", zero_division=0
                        ),
                        balanced=recall_score(
                            y[test], pred, labels=np.unique(y[test]), average="macro"
                        ),
                        **stats,
                    )
                )
    print(name, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.concat([run(name) for name in spec]).to_csv("results/folds.csv", index=False)
