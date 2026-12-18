.PHONY: setup lint test data baseline train train-all summarize evaluate explain robustness export benchmark serve demo docker-build docker-run

PYTHON ?= python
PIP ?= pip

setup:
	$(PIP) install -r requirements.txt -r requirements-dev.txt
	$(PIP) install -e . --no-deps

lint:
	ruff check src tests scripts

test:
	pytest

data:
	$(PYTHON) -m banking77.data

baseline:
	$(PYTHON) -m banking77.baseline --config configs/baseline.yaml

train:
	$(PYTHON) -m banking77.train_transformer --config configs/transformer.yaml --run-name distilbert_default

train-all:
	$(PYTHON) scripts/run_experiments.py --experiments configs/experiments.yaml

summarize:
	$(PYTHON) scripts/summarize_experiments.py

evaluate:
	$(PYTHON) -m banking77.evaluate

explain:
	$(PYTHON) -m banking77.explain

robustness:
	$(PYTHON) -m banking77.robustness

export:
	$(PYTHON) -m banking77.export_onnx

benchmark:
	$(PYTHON) -m banking77.benchmark

serve:
	uvicorn banking77.api.main:app --host 0.0.0.0 --port 8000

demo:
	$(PYTHON) scripts/demo_requests.py

docker-build:
	docker build -t banking77-api:latest .

docker-run:
	docker run --rm -p 8000:8000 -v $(PWD)/models/onnx:/models -e MODEL_DIR=/models banking77-api:latest
