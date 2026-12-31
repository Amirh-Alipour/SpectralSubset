import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import validate_data, check_is_fitted
from sklearn.utils.multiclass import check_classification_targets
from .optimization import solve, refine, objective, envelope


def _nmi(codes, sizes):
    """Pairwise 2 I / (H_i + H_j) on integer columns via indicator counts."""
    m = len(codes)
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    Z = np.zeros((m, sum(sizes)))
    Z[np.arange(m)[:, None], codes + offsets] = 1
    p = Z.mean(0)
    joint = Z.T @ Z / m

    def log(x):
        return np.log(np.maximum(x, np.finfo(float).tiny))

    H = -np.add.reduceat(p * log(p), offsets)
    term = joint * (log(joint) - log(p[:, None]) - log(p[None, :]))
    info = np.add.reduceat(np.add.reduceat(term, offsets, axis=0), offsets, axis=1)
    return np.clip(2 * info / np.maximum(H[:, None] + H[None, :], 1e-14), 0, 1)


def scores(X, y, bins=5):
    """Bounded Fisher relevance, label NMI, pair NMI and absolute correlation."""
    if not isinstance(bins, int) or not 2 <= bins <= 32:
        raise ValueError("Use 2 to 32 bins")
    classes, Y = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Need at least two classes")
    C = X - X.mean(0)
    D = np.linalg.norm(C, axis=0)
    C /= np.where(D == 0, 1, D)
    C[:, np.ptp(X, axis=0) == 0] = 0
    fisher = sum((Y == j).sum() * C[Y == j].mean(0) ** 2 for j in range(len(classes)))
    cuts = np.quantile(X, np.arange(1, bins) / bins, axis=0)
    cols = []
    for x, t in zip(X.T, cuts.T):
        u = np.unique(x)
        cols.append(
            np.searchsorted(u, x)
            if len(u) <= bins
            else np.searchsorted(np.unique(t), x)
        )
    codes = np.column_stack([*cols, Y])
    S = _nmi(codes, codes.max(0) + 1)
    R = (S[:-1, :-1] + S[:-1, :-1].T) / 2
    P = np.clip(abs(C.T @ C), 0, 1)
    for a in (R, P):
        np.fill_diagonal(a, 0.0)
    return np.clip(fisher, 0, 1), S[:-1, -1], R, P


def quadratic(r, R, k, penalty=1.0, lift=0.0):
    """lift=0 uses linear relevance, lift=1 diagonal. Binary scores coincide."""
    if not 0 <= lift <= 1 or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Invalid lift or penalty")
    A = -penalty * R / (k - 1) if k > 1 else np.zeros_like(R, dtype=float)
    np.fill_diagonal(A, lift * r)
    return A, (1 - lift) * r


class EigenFeatureSelector(SelectorMixin, BaseEstimator):
    """Select k original columns by constrained quadratic optimization."""

    def __init__(
        self,
        n_features=5,
        *,
        relevance="mutual_info",
        redundancy="nmi",
        bins=5,
        penalty=1.0,
        lift=0.0,
        solver="secular",
        rounding="local_search",
        random_state=0,
        max_iter=1000,
        tol=1e-9,
    ):
        self.n_features = n_features
        self.relevance = relevance
        self.redundancy = redundancy
        self.bins = bins
        self.penalty = penalty
        self.lift = lift
        self.solver = solver
        self.rounding = rounding
        self.random_state = random_state
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        check_classification_targets(y)
        if (
            self.relevance not in ("fisher", "mutual_info", "hybrid")
            or self.redundancy not in ("nmi", "pearson")
            or self.rounding not in ("topk", "local_search")
        ):
            raise ValueError("Unknown scoring or rounding option")
        F, I, R, P = scores(X, y, self.bins)
        r = {"mutual_info": I, "fisher": F, "hybrid": (F + I) / 2}[self.relevance]
        k = self.n_features
        A, b = quadratic(
            r, R if self.redundancy == "nmi" else P, k, self.penalty, self.lift
        )
        self.lift_ = self.lift
        self.trace_ = []
        self.trials_ = {}
        if self.solver == "multistart":
            from .optimization import multistart

            if self.rounding != "local_search":
                raise ValueError("multistart requires local_search")
            idx, self.trials_, solutions = multistart(
                r, R if self.redundancy == "nmi" else P, k, self.penalty
            )
            key = min(solutions, key=lambda m: solutions[m].upper)
            self.lift_ = float(key == "diagonal")
            sol = solutions[key]
        elif self.solver == "envelope":
            self.lift_, sol, self.trace_ = envelope(
                r, R if self.redundancy == "nmi" else P, k, penalty=self.penalty
            )
            A, b = quadratic(
                r, R if self.redundancy == "nmi" else P, k, self.penalty, self.lift_
            )
        else:
            sol = solve(
                A, b, k, self.solver, self.tol, self.max_iter, self.random_state
            )
        self.solution_ = sol
        self.scores_ = sol.weights
        if self.solver != "multistart":
            idx = np.argsort(-self.scores_, kind="stable")[:k]
            if self.rounding == "local_search":
                idx, _ = refine(A, b, idx)
        self.support_ = np.isin(np.arange(len(r)), idx)
        self.objective_ = objective(A, b, self.support_)
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_
