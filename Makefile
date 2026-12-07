# One-command reproduction of the BCSD input-representation experiment:   make reproduce
# Steps (each is resumable; finished steps are skipped via .stamps/ and output files):
#   check-config -> env -> [tests] -> gpu -> fetch -> manifest -> check-dataset -> lift -> prepare -> leakage -> train (+eval) -> results
# Needs: bash, GNU make, Python, a CUDA build of PyTorch, and an NVIDIA GPU. On Windows use WSL2 (recommended) or Git Bash with make.
# Everything is controlled by $(CONFIG) (default configs/default.yaml). Fill data.*_projects in it first (see scripts/propose_split.py).
SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.NOTPARALLEL:
.DEFAULT_GOAL := help

# Variables (override on the command line, e.g. make reproduce WORKERS=4)
# RAW must equal data.select.root in the config. SEEDS must equal train.seeds in the config (analyze.py reads that list).
# TRAIN_ARGS are extra train.py args, e.g. TRAIN_ARGS="--micro_batch 64". SKIP_TESTS=1 skips pytest (the torch smoke test has never been run).
# WORKERS is the number of lifting / prepare processes (lower it if RAM is tight).
PYTHON     ?= python
CONFIG     ?= configs/default.yaml
RAW        ?= data/binkit_raw
WORKERS    ?= 8
REPRS      ?= r0 r1 r2 r3
SEEDS      ?= 0
TRAIN_ARGS ?=
SKIP_TESTS ?= 0
POOL       := $(shell $(PYTHON) -c "import yaml;print(max(yaml.safe_load(open('$(CONFIG)'))['eval']['pool_sizes']))" 2>/dev/null || echo 4000)
POOL_SMALL := $(shell $(PYTHON) -c "import yaml;print(min(yaml.safe_load(open('$(CONFIG)'))['eval']['pool_sizes']))" 2>/dev/null || echo 32)

S := .stamps
R := results
EVALS := $(foreach r,$(REPRS),$(foreach s,$(SEEDS),runs/$(r)_seed$(s)/eval.json))
RESULT_FILES := $(R)/analysis_pool$(POOL).txt $(R)/analysis_pool$(POOL_SMALL).txt $(R)/truncation_pool$(POOL).txt $(R)/leakage.txt $(R)/prepare_report.json

.PHONY: help reproduce check-config env gpu data train results inspect clean-runs clean-prepared clean-lifted

help:
	@echo "make reproduce      full pipeline: data -> lift -> prepare -> train/eval r0..r3 -> tables"
	@echo "make data           fetch, manifest, lift, prepare (no GPU needed after 'env')"
	@echo "make train          train + evaluate every representation/seed (resumable)"
	@echo "make results        analysis tables, leakage, truncation analysis into $(R)/"
	@echo "make inspect        list BinKit projects/archs/compilers (useful before editing the config)"
	@echo "variables: CONFIG=$(CONFIG) RAW=$(RAW) WORKERS=$(WORKERS) REPRS='$(REPRS)' SEEDS='$(SEEDS)' SKIP_TESTS=$(SKIP_TESTS)"
	@echo "clean: clean-runs (models+evals), clean-prepared, clean-lifted. The raw dataset is never deleted."

reproduce: check-config env gpu data train results
	@echo; echo "Reproduction finished. Tables and logs are in $(R)/ ; per-run outputs in runs/ ; logs in logs/."

check-config:
	$(PYTHON) scripts/check_config.py $(CONFIG)

# ---------- environment ----------
env: $(S)/env
$(S)/env: requirements.txt
	@mkdir -p $(S) $(R)
	$(PYTHON) -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 'PyTorch has no CUDA. Install the CUDA build first (see README: Running on your NVIDIA GPU).')"
	$(PYTHON) -m pip install -r requirements.txt
ifeq ($(SKIP_TESTS),0)
	$(PYTHON) -m pytest tests/ -q
endif
	{ $(PYTHON) --version; $(PYTHON) -m pip freeze; nvidia-smi 2>&1 || true; } > $(R)/environment.txt
	@touch $@

gpu: $(S)/gpu
$(S)/gpu: $(S)/env $(CONFIG)
	$(PYTHON) scripts/check_gpu.py $(CONFIG) --sizes 32 | tee $(R)/check_gpu.txt
	@touch $@

# ---------- data ----------
data: data/prepared/report.json

$(S)/fetch:
	@mkdir -p $(S) $(RAW)
	@if [ -n "$$(find $(RAW) -type f ! -name '*.7z' -print -quit 2>/dev/null)" ]; then echo "BinKit already extracted in $(RAW), skipping download"; \
	else bash scripts/fetch_binkit.sh $(RAW) || { echo "Download failed. Save binkit_dataset.7z into $(RAW) (from the BinKit README link) and re-run make."; exit 1; }; fi
	@touch $@

inspect: $(S)/fetch
	@mkdir -p $(R)
	$(PYTHON) scripts/inspect_dataset.py $(RAW) | tee $(R)/inspect_dataset.txt

data/manifest.csv: $(S)/fetch $(CONFIG)
	$(PYTHON) scripts/make_manifest.py $(CONFIG)

$(S)/check_dataset: data/manifest.csv
	@mkdir -p $(R)
	$(PYTHON) scripts/check_dataset.py $(CONFIG) --sample 300 | tee $(R)/check_dataset.txt
	@touch $@

# lift_all.py skips binaries that already have an output file, so an interrupted run resumes. If you change norm/lift settings, run clean-lifted.
$(S)/lift: $(S)/check_dataset
	$(PYTHON) scripts/lift_all.py $(CONFIG) --workers $(WORKERS) | tee $(R)/lift_timings.txt
	@touch $@

data/prepared/report.json: $(S)/lift $(CONFIG)
	$(PYTHON) scripts/prepare.py $(CONFIG) --workers $(WORKERS)

# ---------- training + evaluation (one GPU, sequential, resumable via scripts/run_all.sh) ----------
train: $(EVALS)
runs/%/eval.json: data/prepared/report.json $(S)/gpu
	bash scripts/run_all.sh --config $(CONFIG) --python $(PYTHON) --reprs $(word 1,$(subst _seed, ,$*)) --seeds $(word 2,$(subst _seed, ,$*)) -- $(TRAIN_ARGS)

# ---------- results ----------
results: $(RESULT_FILES)

$(R)/prepare_report.json: data/prepared/report.json
	@mkdir -p $(R); cp $< $@

$(R)/leakage.txt: data/prepared/report.json
	@mkdir -p $(R)
	$(PYTHON) scripts/leakage.py | tee $@

$(R)/analysis_pool$(POOL).txt: $(EVALS)
	@mkdir -p $(R)
	$(PYTHON) scripts/analyze.py $(CONFIG) --pool $(POOL) | tee $@

$(R)/analysis_pool$(POOL_SMALL).txt: $(EVALS)
	@mkdir -p $(R)
	$(PYTHON) scripts/analyze.py $(CONFIG) --pool $(POOL_SMALL) | tee $@

$(R)/truncation_pool$(POOL).txt: $(EVALS)
	@mkdir -p $(R)
	$(PYTHON) scripts/truncation_analysis.py --pool $(POOL) --out $(R)/truncation_analysis.json | tee $@

# ---------- cleaning (never touches the raw dataset) ----------
clean-runs:
	rm -rf runs logs $(R)
clean-prepared:
	rm -rf data/prepared
clean-lifted:
	rm -rf data/lifted $(S)/lift data/prepared
