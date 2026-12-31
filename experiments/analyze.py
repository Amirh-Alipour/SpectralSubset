"""Data-set level paired inference and publication figures."""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from itertools import combinations
import matplotlib.pyplot as plt
from pathlib import Path

out = Path("results")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#153249",
        "axes.labelcolor": "#153249",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b9c5ce",
        "xtick.color": "#385266",
        "ytick.color": "#385266",
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)
ink, teal, amber, red = "#173a53", "#00877d", "#d68d26", "#bf4d45"


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / (name + "." + ext), dpi=170, bbox_inches="tight")
    plt.close(fig)


def summarize():
    df = pd.read_csv(out / "folds.csv")
    assert (
        len(df) == 7480
        and not df.duplicated(["dataset", "model", "method", "fold"]).any()
    )

    def stability(s):
        sets = [set(x.split()) for x in s]
        return np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])

    grouped = df.groupby(["model", "dataset", "method"])
    avg = grouped[["accuracy", "macro_f1", "balanced", "n", "m", "classes", "k"]].mean()
    avg["jaccard"] = grouped.features.apply(stability)
    avg.to_csv(out / "summary.csv")
    print(
        avg.groupby(["model", "method"])
        .mean()[["accuracy", "macro_f1", "balanced", "jaccard"]]
        .round(4)
    )
    tests = []
    for model in ("SVM", "Tree"):
        table = avg.loc[model].macro_f1.unstack()
        chi, p = friedmanchisquare(*table.values.T)
        rng = np.random.default_rng(91)
        rows = []
        for m in table.columns.drop("LinearSwap"):
            d = (table.LinearSwap - table[m]).round(12).values
            low, high = np.quantile(
                rng.choice(d, (10000, len(d))).mean(1), [0.025, 0.975]
            )
            raw = wilcoxon(d, method="asymptotic").pvalue if np.any(d) else 1.0
            rows.append(
                dict(
                    model=model,
                    friedman=chi,
                    overall=p,
                    against=m,
                    mean=d.mean(),
                    median=np.median(d),
                    low=low,
                    high=high,
                    wins=sum(d > 0),
                    ties=sum(d == 0),
                    losses=sum(d < 0),
                    p=raw,
                )
            )
        rows.sort(key=lambda z: z["p"])
        prev = 0
        for i, row in enumerate(rows):
            prev = max(prev, min(1, row["p"] * (len(rows) - i)))
            row["holm"] = prev
        tests.extend(rows)
    pd.DataFrame(tests).to_csv(out / "paired.csv", index=False)
    t = avg.loc["SVM"].macro_f1.unstack()
    d = (t.LinearSwap - t.All).sort_values() * 100
    fig, ax = plt.subplots(figsize=(7.4, 5.9))
    ax.barh(d.index, d, color=np.where(d > 0, teal, red), height=0.64)
    ax.axvline(0, color=ink, lw=0.8)
    ax.grid(axis="x", color="#e3ebef")
    ax.set_xlabel("Macro F1 difference (percentage points)")
    ax.set_title(
        "LinearSwap versus all features  /  linear SVM", loc="left", fontweight="bold"
    )
    save(fig, "paired")
    return avg


def plots():
    e = pd.read_csv(out / "exact.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.5))
    order = ["Power", "Diagonal", "Linear", "Envelope"]
    for j, c in enumerate(["before", "after"]):
        s = e.assign(hit=abs(e.opt - e[c]) < 1e-8).groupby("method").hit.sum()[order]
        bars = ax.barh(
            np.arange(4) + 0.18 * (2 * j - 1),
            s,
            0.34,
            color=[ink, teal][j],
            label=["Top k", "After swaps"][j],
        )
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_yticks(range(4), order)
    ax.set_xlim(0, 220)
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.28), ncol=2, frameon=False)
    ax.set_title("Exact hits out of 200", loc="left", weight="bold")
    for j, m in enumerate(order[1:]):
        a = e[e.method == m]
        bx.plot(
            np.sort(a.relaxed - a.opt),
            np.arange(1, 201) / 200,
            label=m,
            color=[amber, ink, teal][j],
            lw=2,
        )
    bx.set_xlabel("Relaxation gap (absolute units)")
    bx.grid(color="#e3ebef")
    bx.set_title("Cumulative fraction of cases", loc="left", weight="bold")
    bx.legend(frameon=False, loc="lower right")
    save(fig, "bounds")
    s = pd.read_csv(out / "sweep.csv").groupby("penalty").mean()
    a = pd.read_csv(out / "scaling.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.6))
    for m, c in zip(["signal", "redundant", "noise"], [teal, ink, red]):
        ax.plot(s.index, s[m], ".-", label=m, color=c, lw=2)
    ax.set_xlabel("Penalty")
    ax.set_title("Mean count among 20 selections", loc="left", weight="bold")
    ax.legend(frameon=False)
    for m, c, l in [
        ("dense_MB", ink, "Dense storage"),
        ("peak_MB", teal, "Operator peak"),
    ]:
        bx.loglog(a.n, a[m], "o-", label=l, color=c)
    bx.legend(frameon=False)
    bx.set_title("Squared correlation  /  MB", loc="left", weight="bold")
    bx.set_xlabel("Features (80 samples)")
    for x in (ax, bx):
        x.grid(color="#e3ebef")
    save(fig, "sensitivity")


if __name__ == "__main__":
    plots()
    summarize()
