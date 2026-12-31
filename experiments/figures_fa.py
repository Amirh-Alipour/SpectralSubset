"""Typeset figure labels with the Persian font of the thesis."""

from pathlib import Path
import pandas as pd
from math import log10
import numpy as np
from eigenfs import quadratic
from eigenfs.optimization import solve

out = Path("thesis/figs")


def figure(name, lines):
    (out / (name + ".tex")).write_text(
        "\n".join(
            [r"\begin{tikzpicture}[font=\small]", *lines, r"\end{tikzpicture}", ""]
        )
    )


def bars():
    d = (
        pd.read_csv("results/summary.csv")
        .query('model=="SVM"')
        .pivot(index="dataset", columns="method", values="macro_f1")
    )
    v = ((d.LinearSwap - d.All) * 100).sort_values()
    L = []
    for x in [-30, -20, -10, 0]:
        L.append(
            rf"\draw[gray!35] ({x * 0.24},-.3)--({x * 0.24},11) node[above,black] {{"
            + "$"
            + str(x)
            + "$};"
        )
    for i, (s, f) in enumerate(v.items()):
        y = i * 0.50
        color = "teal!80!black" if f > 0 else "black!50"
        anchor = "east" if f < 0 else "west"
        L.append(
            rf"\fill[{color}] (0,{y - 0.155}) rectangle ({f * 0.24:.5f},{y + 0.155});"
        )
        L.append(
            rf"\node[anchor={anchor}] at ({f * 0.24:.5f},{y}) {{$ " + f"{f:.1f}" + "$};"
        )
        L.append(rf"\node[anchor=west] at (2.1,{y}) {{\lr{{{s}}}}};")
    L.append(r"\draw (0,-.3)--(0,11);")
    figure("paired", L)


def chart(name, curves, xs, ys, xlab, ylab, log=False):
    X = lambda x: (x - xs[0]) / (xs[-1] - xs[0]) * 10.6
    Y = lambda y: (y - ys[0]) / (ys[-1] - ys[0]) * 4.7
    L = []
    for y in ys:
        label = "10^{" + str(y) + "}" if log else str(y)
        L.append(
            rf"\draw[gray!35] (10.6,{Y(y)})--(0,{Y(y)}) node[left,black] {{$"
            + label
            + "$};"
        )
    for x in xs:
        L.append(rf"\node[below] at ({X(x)},0) {{$ " + str(x) + "$};")
    L.append(
        rf"\draw (0,4.7)--(0,0)--(10.6,0);\node at (5.3,-.9) {{\rl{{{xlab}}}}};\node[rotate=90] at (-1.25,2.35) {{\rl{{{ylab}}}}};"
    )
    for i, (label, points) in enumerate(curves):
        color = ["teal!80!black", "black,dashed", "blue!75!black,dotted"][i]
        xy = " ".join(f"({X(x):.4f},{Y(y):.4f})" for x, y in points)
        L.append(rf"\draw[very thick,{color}] plot coordinates {{" + xy + "};")
        start = 3.7 * i + 0.1
        L.append(
            rf"\draw[very thick,{color}] ({start},5.25)--++(.75,0) node[anchor=west,black] {{\rl{{{label}}}}};"
        )
    figure(name, L)


bars()
s = pd.read_csv("results/sweep.csv").groupby("penalty").mean()
chart(
    "noise",
    [
        (label, s[c].items())
        for label, c in [("مولد", "signal"), ("وابسته", "redundant"), ("نویز", "noise")]
    ],
    [0, 0.2, 0.4, 0.6, 0.8, 1],
    [0, 3, 6, 9, 12, 15, 18],
    r"ضریب جریمه‌ی افزونگی $\lambda$",
    "میانگین تعداد ویژگی‌ها",
)
e = pd.read_csv("results/exact.csv")
plots = []
for lab, m in [("خطی", "Linear"), ("قطری", "Diagonal"), ("کران کمینه", "Envelope")]:
    t = e[e.method == m]
    xs = np.sort(t.relaxed - t.opt)
    plots.append((lab, list(zip(xs, np.arange(1, 201) / 200))))
end = int(np.ceil(e.eval("relaxed-opt").max()))
chart(
    "gaps",
    plots,
    [i / 2 for i in range(2 * end + 1)],
    [0, 0.2, 0.4, 0.6, 0.8, 1],
    "شکاف تقریب پیوسته",
    "سهم تجمعی مسائل",
)
rng = np.random.default_rng(156)
r = rng.random(12)
M = rng.random((12, 12))
R = (M + M.T) / 2
np.fill_diagonal(R, 0)
A, b = quadratic(r, R, 2, lift=1)
ref = solve(A, b, 2).value
traces = []
for j, lab in enumerate(["شروع اول", "شروع دوم", "شروع سوم"]):
    h = solve(A, b, 2, "power", seed=j).history
    traces.append((lab, [(i, log10(max(ref - f, 1e-14))) for i, f in enumerate(h)]))
end = int(np.ceil(max(len(x) for _, x in traces) / 100))
chart(
    "power",
    traces,
    [i * 100 for i in range(end + 1)],
    [-14, -11, -8, -5, -2, 1],
    "شماره‌ی تکرار",
    "اختلاف مقدار تابع با جواب مرجع",
    True,
)
