"""Refresh numeric tables in XePersian and the offline interactive viewer."""

import pandas as pd
from pathlib import Path

a = pd.read_csv("results/summary.csv")
out = Path("thesis/tables")


def rows(file, lines):
    (out / (file + ".tex")).write_text(
        "".join(
            " & ".join(
                [line[0]] + [("$" + v + "$" if v != "---" else "---") for v in line[1:]]
            )
            + r" \\"
            + "\n"
            for line in lines
        )
    )


def name(s):
    return r"\lr{" + s + "}"


def num(x):
    return f"{x:.3f}"


g = a.groupby(["method", "model"]).mean(numeric_only=True)
rows(
    "methods",
    [
        [
            name(m),
            *[
                num(g.loc[(m, c), x])
                for c in ("SVM", "Tree")
                for x in ("accuracy", "macro_f1")
            ],
            num(g.loc[(m, "SVM"), "jaccard"]),
        ]
        for m in sorted(a.method.unique())
    ],
)
for model in ["SVM", "Tree"]:
    b = a[a.model == model].set_index(["dataset", "method"])
    rows(
        model,
        [
            [
                name(d),
                str(int(b.loc[(d, "LinearSwap"), "n"])),
                str(int(b.loc[(d, "LinearSwap"), "k"])),
                *[
                    num(b.loc[(d, m), "macro_f1"])
                    for m in ["All", "MI", "mRMR", "Diagonal", "LinearSwap"]
                ],
            ]
            for d in sorted(a.dataset.unique())
        ],
    )
e = pd.read_csv("results/exact.csv")
rows(
    "hits",
    [
        [
            name(m),
            str(int((abs(h.opt - h.before) < 1e-8).sum())),
            str(int((abs(h.opt - h.after) < 1e-8).sum())),
            num((h.relaxed - h.opt).mean()) if m != "Power" else "---",
            num((h.opt - h.after).mean()),
        ]
        for m, h in e.groupby("method")
    ],
)
z = pd.read_csv("results/nested.csv").groupby("dataset").mean()
rows(
    "nested",
    [
        [name(m), *[num(h[x]) for x in ["fixed", "tuned", "pct", "penalty"]]]
        for m, h in z.iterrows()
    ],
)
p = pd.read_csv("results/paired.csv")
for model in ["SVM", "Tree"]:
    rows(
        "test" + model,
        [
            [
                name(h.against),
                str(h.wins),
                str(h.ties),
                str(h.losses),
                *[f"{h[x]:.4f}" for x in ["mean", "low", "high", "holm"]],
            ]
            for _, h in p[p.model == model].iterrows()
        ],
    )
html = Path("docs/viewer.template").read_text()
Path("results/explorer.html").write_text(
    html.replace("DATA_HERE", a.to_json(orient="records", double_precision=6))
)
h = pd.read_csv("results/holdout.csv")
labels = {
    "relevance": "Relevance",
    "greedy": "Greedy",
    "linear": "Linear",
    "diagonal": "Diagonal",
    "cheap": "Cheap",
    "random4": "Random4",
    "mixed": "Mixed",
    "multi": "Multi",
}
rows(
    "newcases",
    [
        [
            name(label),
            str(int((abs(h.opt - h[key]) < 1e-8).sum())),
            f"{(h.opt - h[key]).mean():.6f}",
        ]
        for key, label in labels.items()
    ],
)
d = a[a.model == "SVM"].query('method=="LinearSwap"').sort_values("dataset")
rows(
    "data",
    [
        [
            name(z.dataset),
            str(int(z.m)),
            str(int(z.n)),
            str(int(z.classes)),
            str(int(z.k)),
        ]
        for z in d.itertuples()
    ],
)
