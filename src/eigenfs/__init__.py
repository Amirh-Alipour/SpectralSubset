"""Fixed-cardinality supervised filters for dense numeric classification data."""

from .selector import EigenFeatureSelector, scores, quadratic

__all__ = ["EigenFeatureSelector", "scores", "quadratic"]
