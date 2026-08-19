.PHONY: help conda venv install test lint demo smoke data proposals vocabulary features \
        train retrain detect evaluate experiments all docker-build docker-shell docker-test clean

# The interpreter used by every target. Override to run outside the active env:
#   make smoke PYTHON=/path/to/env/bin/python
PYTHON ?= python
CONFIG ?= configs/iccv2011.yaml
VOC ?= data/raw/VOCdevkit/VOC2007

help:
	@echo "Setup"
	@echo "  make conda         Create/update the Conda environment"
	@echo "  make venv          Create a Python venv and install"
	@echo "  make install       Install the project editable"
	@echo "  make docker-build  Build the reference container"
	@echo ""
	@echo "Checks"
	@echo "  make test          Run the test suite"
	@echo "  make lint          ruff + mypy"
	@echo "  make demo          Single-image pipeline demo (no dataset needed)"
	@echo "  make smoke         Full pipeline on tiny synthetic data (NOT a reproduction)"
	@echo ""
	@echo "Pipeline (CONFIG=$(CONFIG))"
	@echo "  make data          Download and verify PASCAL VOC 2007"
	@echo "  make proposals     Selective Search proposals -> data/cache/proposals"
	@echo "  make vocabulary    Visual vocabularies -> checkpoints/vocabularies"
	@echo "  make features      Proposal features -> data/cache/features"
	@echo "  make train         Initial SVM + hard-negative mining -> checkpoints/svm"
	@echo "  make retrain       Re-run training with a different round count"
	@echo "  make detect        Detections -> outputs/detections"
	@echo "  make evaluate      VOC AP/mAP + proposal recall -> outputs/metrics"
	@echo "  make experiments   Ablations and recall curves -> outputs/experiments"
	@echo "  make all           Everything above, in order (EXPENSIVE)"

# ---------------------------------------------------------------- environments
conda:
	conda env update -f environment.yml --prune

venv:
	python3 -m venv .venv
	. .venv/bin/activate && python -m pip install --upgrade pip
	. .venv/bin/activate && pip install -r requirements.txt
	. .venv/bin/activate && pip install -e .

install:
	pip install -e .

docker-build:
	docker build -t selective-search:latest .

docker-shell:
	docker run --rm -it -v "$(PWD)":/workspace -w /workspace selective-search:latest bash

docker-test:
	docker run --rm -v "$(PWD)":/workspace -w /workspace selective-search:latest \
		python -m pytest tests -q

# --------------------------------------------------------------------- checks
test:
	$(PYTHON) -m pytest -v tests

lint:
	ruff check .
	mypy datasets evaluation experiments scripts training detection recognition \
		segmentation selective_search

demo:
	$(PYTHON) main.py --save-visualization outputs/figures/demo.png

# Full pipeline on synthetic data: no download, no GPU, seconds. NOT a reproduction.
smoke:
	PYTHON=$(PYTHON) bash scripts/run_smoke.sh

# ------------------------------------------------------------------- pipeline
data:
	bash scripts/download_voc.sh
	$(PYTHON) scripts/prepare_voc.py --root $(VOC)

proposals:
	$(PYTHON) scripts/generate_proposals.py --config $(CONFIG) --split trainval
	$(PYTHON) scripts/generate_proposals.py --config $(CONFIG) --split test

vocabulary:
	$(PYTHON) -m training.build_vocabulary --image-dir $(VOC)/JPEGImages \
		--descriptor sift --config $(CONFIG) \
		--output checkpoints/vocabularies/sift.npz

features:
	$(PYTHON) scripts/extract_features.py --config $(CONFIG) --split trainval \
		--vocabulary checkpoints/vocabularies/sift.npz
	$(PYTHON) scripts/extract_features.py --config $(CONFIG) --split test \
		--vocabulary checkpoints/vocabularies/sift.npz

train:
	PYTHON=$(PYTHON) bash scripts/train.sh $(CONFIG) trainval

retrain:
	PYTHON=$(PYTHON) bash scripts/retrain.sh $(CONFIG) 2

detect:
	$(PYTHON) scripts/run_detection.py --config $(CONFIG) --split test

evaluate:
	PYTHON=$(PYTHON) bash scripts/evaluate.sh $(CONFIG) test

experiments:
	$(PYTHON) -m experiments.proposal_recall --config $(CONFIG) --split test
	$(PYTHON) -m experiments.proposal_count_vs_recall --config $(CONFIG) --split test
	$(PYTHON) -m experiments.segmentation_quality --config $(CONFIG)
	$(PYTHON) -m experiments.color_descriptor_ablation --config $(CONFIG) --axis color_space

all:
	PYTHON=$(PYTHON) bash scripts/run_all.sh $(CONFIG)

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	@echo "Caches under data/cache and checkpoints/ are NOT removed by `make clean`."
	@echo "Delete them explicitly if you really mean to discard hours of computation."
