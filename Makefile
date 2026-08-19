.PHONY: help conda venv install test lint demo docker-build docker-shell data proposals features train retrain evaluate all clean

help:
	@echo "Available commands:"
	@echo "  make conda         Create/update Conda environment"
	@echo "  make venv          Create Python venv"
	@echo "  make install       Install project editable"
	@echo "  make test          Run tests"
	@echo "  make lint          ruff + mypy"
	@echo "  make demo          Single-image segmentation demo (Phase 1)"
	@echo "  make docker-build  Build Docker image"
	@echo "  make docker-shell  Open shell inside Docker"
	@echo "  make data          Download and prepare VOC"
	@echo "  make proposals     Generate Selective Search proposals"
	@echo "  make features      Extract recognition features"
	@echo "  make train         Initial classifier training"
	@echo "  make retrain       Hard-negative mining + retraining"
	@echo "  make evaluate      Evaluate experiments"
	@echo "  make all           Run full reproduction pipeline"

conda:
	conda env update -f environment.yml --prune

venv:
	python3 -m venv .venv
	. .venv/bin/activate && python -m pip install --upgrade pip
	. .venv/bin/activate && pip install -r requirements.txt
	. .venv/bin/activate && pip install -e .

install:
	pip install -e .

test:
	pytest -v tests

lint:
	ruff check .
	mypy segmentation

demo:
	python main.py --save-visualization outputs/figures/segmentation_demo.png

docker-build:
	docker build -t selective-search:latest .

docker-shell:
	docker run --rm -it \
		-v "$(PWD)":/workspace \
		-w /workspace \
		selective-search:latest bash

data:
	bash scripts/download_voc.sh
	python scripts/prepare_voc.py

proposals:
	python scripts/generate_proposals.py --config configs/train_voc07.yaml

features:
	python scripts/extract_features.py --config configs/train_voc07.yaml

train:
	bash scripts/train.sh

retrain:
	bash scripts/retrain.sh

evaluate:
	bash scripts/evaluate.sh

all:
	bash scripts/run_all.sh

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
