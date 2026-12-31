"""Experimental matrix-free squared-correlation variant (different penalty)."""

import numpy as np
from scipy.sparse.linalg import LinearOperator


def squared_corr(X):
    """Apply off-diagonal squared Pearson correlations in O(m² n) time."""
    Z = X - X.mean(0)
    Z[:, np.ptp(X, axis=0) == 0] = 0
    d = np.linalg.norm(Z, axis=0)
    Z /= np.where(d > 0, d, 1)
    diagonal = (d > 0).astype(float)

    def apply(v):
        x = v.ravel()
        gram = (Z * x) @ Z.T
        return np.einsum("ij,ij->j", Z, gram @ Z) - diagonal * x

    return LinearOperator((len(d), len(d)), matvec=apply, rmatvec=apply, dtype=float)
