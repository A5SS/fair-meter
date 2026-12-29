PYTHON := nice -n 15 env POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -u

all: clean boosting network blend export

download clean boosting network blend export:
	$(PYTHON) src/$@.py

test:
	.venv/bin/ruff check src tests
	.venv/bin/python -m pytest -q

serve:
	python3 -m http.server 4500 --directory web

experiments:
	for part in seeds classic ablation size rolling; do $(PYTHON) src/compare_trees.py $$part || exit 1; done
	$(PYTHON) src/compare_networks.py

report:
	$(PYTHON) src/evaluate.py
	$(PYTHON) src/explain.py
	$(PYTHON) src/figures.py

.PHONY: all experiments report download clean boosting network blend export test serve
