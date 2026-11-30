# Regenerate the committed outputs and run the checks. Needs `pip install -e ".[dev]"`.
#   make results          rerun every script that writes results/ (long: the studies and Monte Carlo dominate)
#   make run_studies      rerun one script (any name from SCRIPTS, or run_uncertainty / run_rom_neural)
#   make results-neural   the neural-ODE ROM comparison (needs `pip install -e ".[neural]"`)
#   make report           rebuild docs/report.pdf (needs pdflatex + latexmk)
#   make cfd              2D OpenFOAM check of the pin-fin correlation (needs OpenFOAM and gmsh; ~25 min)
#   make test / test-all / lint
# Each script run updates its line in results/PROVENANCE.txt (commit and library versions).

PYTHON ?= python3
SCRIPTS := run_hydraulics run_pump_speeds run_flow_temperature run_thermal run_validation run_studies run_operating_map \
           run_facility_flow run_climate_energy run_climate_flow run_transient run_rom run_estimator run_mpc

.PHONY: results results-neural $(SCRIPTS) run_uncertainty run_rom_neural report cfd test test-all lint

results: $(SCRIPTS) run_uncertainty

results-neural: run_rom_neural

$(SCRIPTS) run_rom_neural:
	$(PYTHON) scripts/$@.py
	$(PYTHON) scripts/write_provenance.py $@

# the Monte Carlo summary printed to the console is committed as results/uncertainty.log
run_uncertainty:
	$(PYTHON) scripts/$@.py > results/uncertainty.log
	$(PYTHON) scripts/write_provenance.py $@

report:
	$(MAKE) -C docs

cfd:
	$(PYTHON) cfd/pinfin_cell/run_case.py

test:
	$(PYTHON) -m pytest

test-all:
	$(PYTHON) -m pytest -m ""

lint:
	ruff check .
