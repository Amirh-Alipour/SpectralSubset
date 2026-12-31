# SpectralSubset
### Spectral Relaxations for Fixed-Cardinality Feature Selection

[![Numerical checks](https://github.com/Amirh-Alipour/SpectralSubset/actions/workflows/tests.yml/badge.svg)](https://github.com/Amirh-Alipour/SpectralSubset/actions/workflows/tests.yml)

Does a tighter optimization bound lead to better predictions? This numerical linear algebra study tests that question with 700 exactly enumerated problems and 7,480 classification evaluations.

[Release v0.1.0](https://github.com/Amirh-Alipour/SpectralSubset/releases/tag/v0.1.0) · [Persian research report](thesis/thesis.pdf) · [Interactive comparison](results/explorer.html) · [Start here](notebooks/01_selection.ipynb) · [Methods and data](docs/protocol.md)

The accompanying Python package, `eigenfs`, selects exactly *k* original columns of a dense classification dataset. It pairs a spherical relaxation with one-for-one exchanges. The accompanying experiments separate optimization error, rounding loss and predictive performance.

This is an independent implementation based on Amirhossein Alipour Moghaddam's numerical linear algebra course report, motivated by [Benkessirat & Benblidia (2022)](https://doi.org/10.1016/j.jksuci.2021.06.017). Full-text verification of the article is pending. The definitions, experiments and numerical outputs here are specific to this repository. The AI-assisted research draft is for author review.

## Evidence

| Experiment | Observation |
|---|---|
| 200 enumerated problems, 12 variables | Diagonal top-k rounding recovered 73 optima. Adding exchanges recovered 185. Tightening the spherical bound before exchanges gave 186. |
| 500 fresh problems, 14 variables | Four starts including two spectral ones found 496 optima. Replacing the two spectral starts with two random starts also found 496. |
| 22 datasets, 17 methods, 2 models, 10 evaluations each | LinearSwap averaged 0.674 macro F1 with a linear SVM, versus 0.669 for greedy mRMR and 0.740 with all features. |
| Paired SVM comparison to mRMR | 6 wins, 4 ties, 12 losses. Mean difference +0.0047, bootstrap interval −0.012 to +0.027, Holm-adjusted p = 1. |
| Exploratory transfer study | Spectral starts improved the training objective over two cheap starts in 11 of 220 fits. Average macro F1 moved from 0.6723 to 0.6712. |

![Exact optimization and rounding](results/bounds.png)

Use the simple starts as controls. The strongest evidence here concerns local refinement and numerical bounds. The results do not establish predictive superiority. Download the [offline HTML file](results/explorer.html) and open it locally to compare any two methods. It embeds the aggregate results and needs no server.

## Quick start

Run from this repository with Python 3.12. For the archived numerical environment, install the direct versions in requirements.txt first.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
~~~

~~~python
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from eigenfs import EigenFeatureSelector

X, y = load_iris(return_X_y=True)
pipe = make_pipeline(StandardScaler(), EigenFeatureSelector(2, solver="multistart"),
                     LinearSVC(random_state=0))
print(cross_val_score(pipe, X, y, scoring="f1_macro", cv=5))
~~~

Install JupyterLab separately for the [selection demo](notebooks/01_selection.ipynb), [exact failure case](notebooks/02_bounds.ipynb) and [paired analysis](notebooks/03_evidence.ipynb). All three use local or built-in data.

## Reproduction

| Command | Output |
|---|---|
| `make test` | Numerical and pipeline tests, offline |
| `make controlled` | Enumeration, synthetic recovery, fresh cases, operator scaling |
| `make study` | Download and check UCI archives, rerun controlled and real-data experiments |
| `make tables` | Recreate figures, TeX rows and offline dashboard from saved CSVs |
| `make report` | Refresh tables and build the Persian PDF in four XeLaTeX passes and one BibTeX run |

Use GNU Make, gzip, Linux, XeLaTeX with XePersian, bidi, standard LaTeX extras, TikZ and BibTeX. See the [Persian build notes and template credits](thesis/README.md). Numeric tables update from CSV. Check narrative numbers manually after changing experiments. Use a clean copy for reruns because outputs are overwritten. Raw UCI archives are excluded.

## Interpretation and scope

The selector expects finite numeric data. Fit encoders, imputers and the selector inside each training fold. The five-bin estimator can be biased in small samples. Ordinal coding can impose artificial order on nominal variables. Repeated source families reduce the effective number of independent datasets. Statistical comparisons are exploratory. Timings are machine-dependent.

The [source](src/eigenfs) includes dense solvers plus a separate squared-correlation operator. The operator demonstration at 20,000 dimensions is a matrix-vector product only. The default dense mutual-information selector should not be used at this scale.

This draft has no public redistribution license for the original work yet. Third-party fonts and datasets retain their own terms. Review [citation metadata](CITATION.cff) before publication.

## Research topics

[Feature selection](https://github.com/topics/feature-selection) · [Numerical linear algebra](https://github.com/topics/numerical-linear-algebra) · [Quadratic optimization](https://github.com/topics/quadratic-optimization) · [Spectral methods](https://github.com/topics/spectral-methods) · [Mutual information](https://github.com/topics/mutual-information) · [Scikit-learn](https://github.com/topics/scikit-learn) · [Reproducible research](https://github.com/topics/reproducible-research)
