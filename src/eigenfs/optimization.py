"""Maximize w'Aw + b'w under sum(w)=||w||²=k. Indices are zero based."""

from dataclasses import dataclass
from itertools import combinations
from math import comb
import numpy as np
from scipy.linalg import eigh, helmert
from scipy.optimize import brentq


@dataclass
class Solution:
    weights: np.ndarray
    value: float
    residual: float
    iterations: int
    history: list
    upper: float | None = None


def objective(A, b, w):
    return float(w @ (A @ w + b))


def _validate(A, b, k):
    n = len(b)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError("k must be an integer between 1 and n")
    if (
        A.shape != (n, n)
        or b.shape != (n,)
        or not np.allclose(A, A.T, rtol=1e-13, atol=1e-14)
    ):
        raise ValueError("Expected symmetric A and a vector b")
    if not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite inputs")


def exact(A, b, k, limit=200000):
    """Independent enumeration for small instances."""
    _validate(A, b, k)
    if comb(len(b), k) > limit:
        raise ValueError("Enumeration budget exceeded")

    def score(s):
        return float(A[np.ix_(s, s)].sum() + b[list(s)].sum())

    s = max(combinations(range(len(b)), k), key=score)
    return np.array(s), score(s)


def _sphere(H, g, r):
    # Solve in terms of delta = multiplier - largest eigenvalue.
    d, V = eigh(H)
    h = V.T @ g
    gaps = d[-1] - d
    scale = max(abs(d).max(), np.linalg.norm(h) / r, np.finfo(float).tiny)
    tol = 64 * np.finfo(float).eps * scale
    top = gaps <= tol
    y = np.zeros_like(g)
    y[~top] = h[~top] / gaps[~top]
    if np.linalg.norm(h[top]) <= tol * r and np.linalg.norm(y) <= r:
        # Hard case, including repeated largest eigenvalues and g = 0.
        y[-1] = np.sqrt(max(0.0, r * r - y @ y))
        return V @ y, d[-1], 0

    def phi(t):
        return np.linalg.norm(h / (gaps + t)) - r

    lo = max(np.linalg.norm(h[gaps == 0]) / r * 0.5, np.finfo(float).tiny)
    hi = 2 * np.linalg.norm(h) / r
    delta, info = brentq(
        phi,
        lo,
        hi,
        xtol=np.finfo(float).tiny,
        rtol=1e-14,
        full_output=True,
        maxiter=500,
    )
    return V @ (h / (gaps + delta)), d[-1] + delta, info.iterations


def solve(A, b, k, method="secular", tol=1e-9, max_iter=1000, seed=0):
    """Dense global spherical solution or shifted projected ascent."""
    _validate(A, b, k)
    n = len(b)
    if method not in ("secular", "power") or tol <= 0 or max_iter < 1:
        raise ValueError("Invalid solver or stopping parameters")
    m = np.full(n, k / n)
    r = np.sqrt(k * (n - k) / n)
    if not r:
        f = objective(A, b, m)
        return Solution(m, f, 0.0, 0, [f], f)
    g = A @ m + b / 2
    g -= g.mean()
    history = []
    if method == "secular":
        Q = helmert(n).T
        y, mu, it = _sphere(Q.T @ A @ Q, Q.T @ g, r)
        u = Q @ y
        u *= r / np.linalg.norm(u)
    else:
        shift = np.linalg.norm(A, np.inf)
        u = np.random.default_rng(seed).normal(size=n)
        u -= u.mean()
        u *= r / np.linalg.norm(u)
        history.append(objective(A, b, m + u))
        for it in range(1, max_iter + 1):
            v = A @ u + g + shift * u
            v -= v.mean()
            norm = np.linalg.norm(v)
            if norm == 0:
                break
            v *= r / norm
            history.append(objective(A, b, m + v))
            step = np.linalg.norm(v - u)
            u = v
            if step <= tol * r:
                break
    grad = A @ u + g
    grad -= grad.mean()
    if method == "power":
        mu = u @ grad / (r * r)
    res = np.linalg.norm(grad - mu * u)
    f = objective(A, b, m + u)
    # Residual correction for the global solver, subject to floating point error.
    return Solution(
        m + u,
        f,
        res,
        it,
        history or [f],
        f + 4 * r * res if method == "secular" else None,
    )


def refine(A, b, indices, max_steps=1000):
    """Best improving 1-for-1 exchange with incremental score updates."""
    n = len(b)
    _validate(A, b, len(indices))
    mask = np.zeros(n, dtype=bool)
    if np.any(np.asarray(indices) < 0) or np.any(np.asarray(indices) >= n):
        raise ValueError("Invalid indices")
    mask[indices] = True
    if mask.sum() != len(indices):
        raise ValueError("Repeated index")
    d = A.diagonal()
    p = 2 * (A @ mask) + b
    history = [objective(A, b, mask)]
    for _ in range(max_steps):
        i = np.flatnonzero(mask)
        j = np.flatnonzero(~mask)
        if not len(j):
            break
        gain = (p[j] + d[j])[None, :] + (d[i] - p[i])[:, None] - 2 * A[np.ix_(i, j)]
        a, c = np.unravel_index(gain.argmax(), gain.shape)
        if gain[a, c] <= 1e-12 * (1 + abs(history[-1])):
            break
        old, new = i[a], j[c]
        mask[old], mask[new] = False, True
        p += 2 * (A[:, new] - A[:, old])
        history.append(history[-1] + gain[a, c])
    return np.flatnonzero(mask), history


def envelope(r, R, k, steps=14, penalty=1.0):
    """Minimize the spherical upper bound over equivalent diagonal lifts.

    The active affine slope is a subgradient, even for a nonunique maximizer.
    Returns (best tested alpha, solution, list of alpha/value/slope triples).
    """
    from .selector import quadratic

    lo, hi = 0.0, 1.0
    trace = []
    best = None
    for i in range(steps + 2):
        alpha = float(i) if i < 2 else (lo + hi) / 2
        A, b = quadratic(r, R, k, penalty, alpha)
        sol = solve(A, b, k)
        w = sol.weights
        slope = float(r @ (w * w - w))
        trace.append((alpha, sol.value, slope))
        if best is None or sol.upper < best[1].upper:
            best = (alpha, sol)
        if i >= 2:
            if slope > 0:
                hi = alpha
            else:
                lo = alpha
    return best[0], best[1], trace


def multistart(r, R, k, penalty=1.0):
    """Refine two inexpensive and two spectral starts under the SAME objective."""
    from .selector import quadratic

    A, b = quadratic(r, R, k, penalty, 0.0)
    _validate(A, b, k)
    chosen = []
    for _ in range(k):
        gain = b + 2 * A[:, chosen].sum(1)
        gain[chosen] = -np.inf
        chosen.append(int(gain.argmax()))
    starts = {
        "relevance": np.argsort(-r, kind="stable")[:k],
        "greedy": np.array(chosen),
    }
    solutions = {}
    for name, t in [("linear", 0.0), ("diagonal", 1.0)]:
        s = solve(*quadratic(r, R, k, penalty, t), k)
        starts[name] = np.argsort(-s.weights, kind="stable")[:k]
        solutions[name] = s
    trials = {name: refine(A, b, idx) for name, idx in starts.items()}
    winner = max(trials, key=lambda key: trials[key][1][-1])
    return trials[winner][0], trials, solutions
