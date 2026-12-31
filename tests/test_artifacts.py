"""Cross-check headline claims using only archived CSV and the standard library."""

import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict


def read(name):
    with (
        Path(__file__).resolve().parents[1] / "results" / (name + ".csv")
    ).open() as f:
        return list(csv.DictReader(f))


def test_optimization_results():
    d = read("exact")
    assert len(d) == 800
    for m, x, y in [("Diagonal", 73, 185), ("Linear", 91, 182), ("Envelope", 101, 186)]:
        rows = [r for r in d if r["method"] == m]
        assert len(rows) == 200
        assert all(
            float(r["relaxed"]) + 1e-8 >= float(r["opt"]) >= float(r["after"]) - 1e-8
            for r in rows
        )
        for col, n in [("before", x), ("after", y)]:
            assert sum(abs(float(r[col]) - float(r["opt"])) < 1e-8 for r in rows) == n
    h = read("holdout")
    assert len(h) == 500
    for col, n in [("mixed", 496), ("multi", 496), ("cheap", 479)]:
        assert sum(abs(float(r[col]) - float(r["opt"])) < 1e-8 for r in h) == n


def test_matched_folds():
    d = read("folds")
    assert len(d) == 7480
    g = defaultdict(dict)
    for r in d:
        ids = list(map(int, r["features"].split()))
        assert len(set(ids)) == len(ids) == int(r["k"])
        assert min(ids) >= 0 and max(ids) < int(r["n"])
        g[r["model"], r["dataset"], r["method"]][int(r["fold"])] = float(r["macro_f1"])
    assert len(g) == 748 and all(set(v) == set(range(10)) for v in g.values())
    for r in read("summary"):
        assert (
            abs(
                float(r["macro_f1"])
                - mean(g[r["model"], r["dataset"], r["method"]].values())
            )
            < 1e-10
        )
