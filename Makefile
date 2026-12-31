export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export MPLBACKEND = Agg
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)
.PHONY: test study controlled data report tables pdf
test:
	python -m pytest -q
data:
	python experiments/download.py
controlled:
	python experiments/controlled.py
	python experiments/starts.py
	python experiments/holdout.py
	python experiments/scaling.py
study: data controlled
	python experiments/benchmark.py
	python experiments/tuning.py
	python experiments/transfer.py
tables:
	python experiments/analyze.py
	python experiments/witness.py
	python experiments/report.py
	python experiments/figures_fa.py
pdf:
	sh thesis/build.sh
report: tables
	$(MAKE) pdf
