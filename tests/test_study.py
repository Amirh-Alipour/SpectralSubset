import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
from eigenfs import EigenFeatureSelector, quadratic, scores
from eigenfs.optimization import solve, objective, exact, envelope, refine


@pytest.mark.parametrize("seed", range(10))
def test_bounds(seed):
    rng = np.random.default_rng(seed)
    k = 1 + seed % 7
    T = rng.normal(size=(7, 7))
    A = T + T.T
    b = rng.normal(size=7)
    ids, best = exact(A, b, k)
    s = solve(A, b, k)
    assert s.residual < 1e-9 and best <= s.upper + 1e-10
    p = solve(A, b, k, "power", seed=seed)
    assert max(p.history) <= s.upper + 1e-9
    assert np.all(np.diff(p.history) >= -1e-10)
    for z in (p, s):
        assert np.allclose([z.weights.sum(), z.weights @ z.weights], k)
        idx, h = refine(A, b, np.argsort(-z.weights)[:k])
        assert np.all(np.diff(h) > 0)
        assert h[-1] <= best + 1e-9
        for i in idx:
            for j in set(range(7)) - set(idx):
                w = np.isin(np.arange(7), list(set(idx) - {i} | {j}))
                assert objective(A, b, w) <= h[-1] + 1e-9


def test_equivalence():
    r = np.array([0.7, 0.2, 0.5, 0.1])
    R = np.ones((4, 4)) - np.eye(4)
    w = np.array([1.0, 0.0, 1.0, 0.0])
    for t in np.linspace(0, 1, 8):
        A, b = quadratic(r, R, 2, lift=t)
        assert np.isclose(objective(A, b, w), -0.8)
    t, s, h = envelope(r, R, 2)
    assert s.value <= min(h[0][1], h[1][1]) + 1e-10
    for a, f, d in h:
        for c, g, _ in h:
            assert f + (c - a) * d <= g + 1e-10


@pytest.mark.parametrize("n,k", [(1, 1), (5, 2), (6, 1), (8, 7)])
def test_repeated(n, k):
    for c in [-1.0, 0.0, 2.0]:
        s = solve(c * np.eye(n), np.ones(n), k)
        assert np.isclose(s.value, k * (1 + c))


@pytest.mark.parametrize("solver", ["secular", "power", "envelope", "multistart"])
def test_pipeline(solver):
    X, y = load_iris(return_X_y=True, as_frame=True)
    estimator = EigenFeatureSelector(2, solver=solver)
    pipe = make_pipeline(clone(estimator), DecisionTreeClassifier(random_state=0))
    pipe.fit(X, y)
    assert pipe.score(X, y) > 0.9
    assert len(pipe[0].get_feature_names_out()) == 2
    assert pipe[0].transform(X).shape == (150, 2)


def test_constant():
    x = np.array([0, 1, 0, 1])
    F, I, R, P = scores(np.column_stack([x, x, np.ones(4)]), x)
    assert np.allclose(I, [1, 1, 0]) and np.allclose(F, I)
    assert np.isclose(R[0, 1], 1) and np.allclose(P, R)


def test_invalid():
    with pytest.raises(ValueError):
        solve(np.eye(3), np.ones(3), 4)
    with pytest.raises(ValueError):
        exact(np.eye(40), np.ones(40), 20)
    with pytest.raises(ValueError):
        solve(np.triu(np.ones((4, 4))), np.ones(4), 2)


def test_matrix_free():
    from eigenfs.operator import squared_corr

    X = np.random.default_rng(0).normal(size=(20, 80))
    X[:, 0] = 1
    R = np.zeros((80, 80))
    R[1:, 1:] = np.corrcoef(X[:, 1:].T) ** 2
    np.fill_diagonal(R, 0)
    assert np.allclose(squared_corr(X) @ np.arange(80.0), R @ np.arange(80.0))


def test_multistart_dominates_each_start():
    from eigenfs.optimization import multistart

    X, y = load_iris(return_X_y=True)
    _, r, R, _ = scores(X, y)
    ids, trials, sols = multistart(r, R, 2)
    A, b = quadratic(r, R, 2)
    v = objective(A, b, np.isin(np.arange(4), ids))
    assert np.isclose(v, max(h[-1] for _, h in trials.values()))
    assert v <= min(s.upper for s in sols.values()) + 1e-10
    est = EigenFeatureSelector(2, solver="multistart").fit(X, y)
    np.testing.assert_array_equal(est.get_support(indices=True), ids)
    assert np.isclose(est.objective_, v)
