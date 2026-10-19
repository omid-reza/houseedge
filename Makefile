# HouseEdge step chain (CLAUDE.md, "Fixed file names of the chain"). Run from the project
# root. Targets only submit Slurm jobs, or print the command for steps that run on a login
# node (downloads, model caching, API models, wandb sync); nothing heavy runs from make.

HOUSEEDGE_ENV ?= /scratch/omidreza/houseedge_env
PYTEST ?= $(HOUSEEDGE_ENV)/bin/pytest
SLURM_LOGS := outputs/slurm_logs

.PHONY: help download env models build pilot audit mitigation judge score analyze sync test clean

help:
	@echo "make download    print the login-node command for jobs/00_download_data.sbatch"
	@echo "make env         sbatch jobs/01_setup_env.sbatch"
	@echo "make models      print the login-node command for jobs/02_cache_models.sbatch"
	@echo "make build       sbatch jobs/03_build_benchmark.sbatch"
	@echo "make pilot       submit configs/pilot.json"
	@echo "make audit       submit configs/audit_core.json; print the configs/audit_api.json command"
	@echo "make mitigation  submit configs/audit_mitigation.json"
	@echo "make judge       submit configs/judge.json; print the configs/judge_api.json command"
	@echo "make score       sbatch jobs/05_score.sbatch"
	@echo "make analyze     sbatch jobs/06_analyze.sbatch"
	@echo "make sync        print the login-node command for jobs/07_wandb_sync.sh"
	@echo "make test        pytest -q"
	@echo "make clean       bash scripts/clean.sh"

download:
	@echo "On a login node: bash jobs/00_download_data.sbatch"

env:
	mkdir -p $(SLURM_LOGS)
	sbatch jobs/01_setup_env.sbatch

models:
	@echo "On a login node: bash jobs/02_cache_models.sbatch"

build:
	mkdir -p $(SLURM_LOGS)
	sbatch jobs/03_build_benchmark.sbatch

pilot:
	bash scripts/submit_slurm.sh -n pilot

audit:
	bash scripts/submit_slurm.sh -n audit_core
	@echo "API models, on a login node: bash scripts/run.sh -n audit_api"

mitigation:
	bash scripts/submit_slurm.sh -n audit_mitigation

judge:
	bash scripts/submit_slurm.sh -n judge
	@echo "API judge, on a login node: bash scripts/run.sh -n judge_api"

score:
	mkdir -p $(SLURM_LOGS)
	sbatch jobs/05_score.sbatch

analyze:
	mkdir -p $(SLURM_LOGS)
	sbatch jobs/06_analyze.sbatch

sync:
	@echo "On a login node: bash jobs/07_wandb_sync.sh"

test:
	$(PYTEST) -q

clean:
	bash scripts/clean.sh
