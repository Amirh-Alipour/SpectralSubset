"""Recreate an exact case with a strict rounding loss and the power trace."""

from eigenfs import quadratic
from eigenfs.optimization import solve, refine, exact, envelope
import numpy as np
from analyze import plt, save, ink, teal, amber
import pandas as pd


def witness(seed):
    rng = np.random.default_rng(seed)
    n, k = 12, 2 + seed % 4
    r = rng.random(n)
    T = rng.random((n, n))
    R = (T + T.T) / 2
    np.fill_diagonal(R, 0)
    A, b = quadratic(r, R, k, lift=1)
    idx, opt = exact(A, b, k)
    s = solve(A, b, k)
    raw = np.argsort(-s.weights)[:k]
    ids, h = refine(A, b, raw)
    print(seed, k, idx, opt, s.value, raw, ids, h)
    a, sol, trace = envelope(r, R, k)
    print(a, sol.value)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.5))
    x = np.linspace(0, 1, 101)
    ax.plot(
        x,
        [solve(*quadratic(r, R, k, lift=t), k).value for t in x],
        color=ink,
        lw=2,
        label="Relaxed maximum",
    )
    ax.axhline(opt, color=amber, ls="--", label="Discrete optimum")
    ax.scatter([a], [sol.value], color=teal, label="Best tested lift", zorder=4)
    ax.set_xlabel("Diagonal fraction")
    ax.set_title(f"Case {seed}  /  upper envelope", loc="left", weight="bold")
    for j, c in enumerate([ink, amber, teal]):
        p = solve(A, b, k, "power", seed=j)
        bx.semilogy(
            np.maximum(s.value - np.array(p.history), 1e-14),
            label=f"Start {j}",
            color=c,
        )
    bx.set_title(
        "Distance in objective to spherical optimum",
        loc="left",
        weight="bold",
        fontsize=10,
    )
    bx.set_xlabel("Projected power iterations")
    for u in (ax, bx):
        u.grid(color="#e3ebef")
        u.legend(frameon=False, fontsize=8)
    save(fig, "witness")


if __name__ == "__main__":
    e = pd.read_csv("results/exact.csv")
    d = e[(e.method == "Diagonal") & ((e.opt - e.after).abs() < 1e-8)]
    witness(int(d.loc[(d.opt - d.before).idxmax(), "seed"]))
