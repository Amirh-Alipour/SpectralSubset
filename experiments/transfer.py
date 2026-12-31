"""Exploratory transfer of the four-start strategy to matched outer folds."""

from benchmark import splits
from datasets import spec, load, prepare
from eigenfs import scores
from eigenfs.optimization import multistart
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
import pandas as pd
import numpy as np


def run():
    rows = []
    for name in spec:
        X, y, g = load(name)
        k = int(np.ceil(X.shape[1] * 0.2))
        for fold, tr, te in splits(X, y, g):
            a, b = prepare(X, tr, te)
            _, r, R, _ = scores(a, y[tr])
            ids, trial, _ = multistart(r, R, k)
            for key, keys in [
                ("cheap", ["relevance", "greedy"]),
                ("multi", list(trial)),
            ]:
                best = max(keys, key=lambda m: trial[m][1][-1])
                idx, h = trial[best]
                pred = (
                    LinearSVC(max_iter=10000, random_state=100 + fold)
                    .fit(a[:, idx], y[tr])
                    .predict(b[:, idx])
                )
                rows.append(
                    dict(
                        dataset=name,
                        fold=fold,
                        method=key,
                        start=best,
                        value=h[-1],
                        macro_f1=f1_score(
                            y[te], pred, average="macro", zero_division=0
                        ),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv("results/transfer.csv", index=False)
    t = df.pivot(index=["dataset", "fold"], columns="method", values="value")
    print(sum(t.multi > t.cheap + 1e-8), df.groupby("method").macro_f1.mean())


if __name__ == "__main__":
    run()
