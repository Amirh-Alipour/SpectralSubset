# Protocol and implementation map

## What is being optimized?

For a set S of size k, maximize sum of relevance minus 2λ/(k−1) times the unordered sum of pairwise redundancy. Omit the penalty for k=1. The relevance vector is r. The symmetric redundancy matrix R has zero diagonal. The binary objective is unchanged when a fraction t of each linear relevance term is placed on the quadratic diagonal.

On the sphere 1ᵀw = wᵀw = k, this invariance disappears. The relaxed optimum U(t) is convex as a pointwise maximum of affine functions. A subgradient at an exact maximizer is rᵀ(w²−w), with componentwise squaring. The envelope search samples both endpoints and 14 midpoints. The best tested bound can be compared with the achieved binary score. This comparison measures the combined cost of relaxation and rounding. It does not certify classifier quality.

A Helmert basis removes the constant direction. After centering at (k/n)1, the radius is sqrt(k(n−k)/n). In reduced coordinates solve (μI−H)u=g at that radius, μ at least the largest eigenvalue. If g misses the top eigenspace and the lower solution fits the radius, fill the remaining norm along a top eigenvector. Repeated eigenvalues can change individual selected indices across platforms. For a feasible u the code adds 4 times radius times stationarity residual to the computed global value as an upper estimate. Floating-point eigensolver errors are not interval-certified.

## API

- `n_features` is the integer feature count. Fit on dense finite numeric X and a multiclass or binary y.
- `relevance` accepts mutual_info, fisher or hybrid. `redundancy` accepts nmi or pearson. The default is normalized binned MI on both sides. The fisher option uses the between/total ratio. Pearson uses absolute correlations.
- `penalty` is nonnegative. The default is 1. Tune inside the training set. `bins` defaults to 5. Low-cardinality variables retain all levels up to that count.
- `solver="secular"` uses the dense reference. Set `lift=0` for linear relevance or 1 for diagonal relevance. `solver="power"` uses projected shifted iteration from a seeded start. Its upper estimate is unavailable. Check iterations against max_iter.
- `solver="envelope"` searches over lift. `solver="multistart"` compares relevance, greedy gain, linear and diagonal starts after exchanges. These two modes determine lift internally. The latter requires local_search.
- `rounding="topk"` skips exchanges. The default local_search uses best improvement with a 1,000-swap cap. `get_support(indices=True)` returns the final subset. `scores_` contains continuous weights before exchanges. In multistart mode the weights and solution_ describe the tighter spherical upper estimate, while trials_ records the discrete runs. `objective_` is the selected training score.

## Source decisions

The uploaded course report uses Fisher scores on p. 9 and MI on p. 13, gives different sphere norms on pp. 12–13 and leaves the diversity transform unspecified. This study resolves the signs explicitly and eliminates the fixed homogeneous coordinate. It contrasts Fisher and normalized MI, and uses the unscaled norm. Its projected iteration is a documented reconstruction. The journal article was identified via Crossref, DOI 10.1016/j.jksuci.2021.06.017. No claim of priority or verbatim replication is made.

The main comparison uses five paired two-fold splits, with stratified group splits for both Musk datasets. Only training data determine medians, ordinal categories, scaling, bin boundaries and feature scores. Unknown categories get −1. Rows with a singleton label in Audiology cannot be stratified into both halves. The two multiple-feature views and the two Musk datasets are related. Iris is from scikit-learn. See datasets.py for exact columns, including ID removal. UCI source links follow below. Check each source's attribution and conditions before downstream use.

- [5 · arrhythmia](https://archive.ics.uci.edu/dataset/5/arrhythmia)
- [8 · audiology standardized](https://archive.ics.uci.edu/dataset/8/audiology+standardized)
- [12 · balance scale](https://archive.ics.uci.edu/dataset/12/balance+scale)
- [13 · balloons](https://archive.ics.uci.edu/dataset/13/balloons)
- [14 · breast cancer](https://archive.ics.uci.edu/dataset/14/breast+cancer)
- [15 · breast cancer wisconsin original](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original)
- [19 · car evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation)
- [33 · dermatology](https://archive.ics.uci.edu/dataset/33/dermatology)
- [42 · glass identification](https://archive.ics.uci.edu/dataset/42/glass+identification)
- [46 · hepatitis](https://archive.ics.uci.edu/dataset/46/hepatitis)
- [50 · image segmentation](https://archive.ics.uci.edu/dataset/50/image+segmentation)
- [52 · ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere)
- [59 · letter recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition)
- [72 · multiple features](https://archive.ics.uci.edu/dataset/72/multiple+features)
- [74 · musk version 1](https://archive.ics.uci.edu/dataset/74/musk+version+1)
- [75 · musk version 2](https://archive.ics.uci.edu/dataset/75/musk+version+2)
- [105 · congressional voting records](https://archive.ics.uci.edu/dataset/105/congressional+voting+records)
- [111 · zoo](https://archive.ics.uci.edu/dataset/111/zoo)
- [143 · statlog australian credit approval](https://archive.ics.uci.edu/dataset/143/statlog+australian+credit+approval)
- [151 · connectionist bench sonar mines vs rocks](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks)

## Reading the files

- exact.csv and starts.csv contain the first 200 objectives and the later initialization ablation. Seed 156 is a selected illustration. holdout.csv uses distinct seeds 10000–10499 and dimension 14. All runs count an exact hit within absolute tolerance 1e−8. Starts share the same objective. Comparisons control the number of starts, not CPU time.
- folds.csv records zero-based features, split, preprocessing score computation and solver times in milliseconds, when applicable. Split 2j and 2j+1 use complementary halves with seed 4003+j. Recreate indices with benchmark.splits. Fit times for a given selector are shared across the two models.
- summary.csv averages ten scores per dataset and classifier. Jaccard averages all 45 pairs of supports. paired.csv compares LinearSwap to 16 alternatives per model. Bootstrap intervals cover mean differences and have no multiplicity correction. Holm applies to the asymptotic Wilcoxon tests. Mean-based intervals and signed ranks answer different questions.
- nested.csv tunes the nominal fraction and penalty jointly in three inner folds. This follow-up uses six datasets. transfer.csv separately compares inexpensive and spectral starts on the existing 220 splits.
- synthetic.csv and sweep.csv use 20 seeds with 20 original informative, 80 redundant, and 400 noise columns. Original signal count and predictive utility are distinct.
- scaling.csv measures seven applications per size after constructing the separate squared-correlation operator. It reports median duration and tracemalloc peak from construction through the loop, excluding input generation. It checks dense agreement only through 1,000 columns.
