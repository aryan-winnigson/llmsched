# Everything is reproducible from a clean checkout:  make all
PY = uv run python
PORT ?= 8000

.PHONY: all test traces sweep figures report explorer serve clean

all: test traces sweep figures report explorer

test:
	uv run pytest

traces:                       ## small committed traces used by tests and the explorer
	$(PY) -m llmsched gen --seed 0 --rho 0.85 --duration 1800 -o traces/sample_rho085_30min_seed0.csv
	$(PY) -m llmsched gen --seed 0 --rho 0.7 --duration 3600 --burst-beta 1.6 -o traces/sample_burst_beta1.6_seed0.csv

sweep:                        ## full grid on evaluation seeds 100-109 -> results/runs.csv (~1 min)
	$(PY) -m llmsched_analysis.experiments

figures:
	$(PY) -m llmsched_analysis.plots

report:                       ## results/results.md + results/criteria.json
	$(PY) -m llmsched_analysis.report

explorer:                     ## explorer/llmsched.zip (the stdlib core for Pyodide) + explorer/data/sweep.json
	$(PY) -m llmsched_analysis.export
	cp traces/sample_rho085_30min_seed0.csv explorer/data/

serve: explorer               ## open http://localhost:$(PORT)   (override: make serve PORT=8001)
	cd explorer && python3 -m http.server $(PORT)

clean:
	rm -rf results explorer/llmsched.zip .pytest_cache
