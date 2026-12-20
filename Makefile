.PHONY: install lint test test-fast gate demo serve lifecycle api-smoke up down

FDM ?= fdm

install:
	pip install -e ".[dev]"

lint:
	ruff check . && mypy fdm tests scripts

test:
	pytest -q

test-fast:  ## skip MLflow / end-to-end CLI tests
	pytest -q -m "not slow"

gate:  ## the CI model-quality gate, locally
	$(FDM) --work-dir .fdm-ci --registry local generate --seed 7 --customers 1200 --days 120
	$(FDM) --work-dir .fdm-ci --registry local features
	$(FDM) --work-dir .fdm-ci --registry local train --trials 3
	$(FDM) --work-dir .fdm-ci --registry local evaluate --min-pr-auc 0.75 --max-cost-per-1k 300 --min-savings-pct 85

demo:  ## full lifecycle: v1 -> drift -> detect -> retrain v2 -> gate
	$(FDM) --work-dir .fdm-demo demo

lifecycle:  ## the same lifecycle as individual CLI steps
	bash scripts/lifecycle.sh

serve:  ## needs a champion in the registry (run `make demo` with FDM_WORK_DIR=.fdm-demo first)
	FDM_WORK_DIR=.fdm-demo uvicorn fdm.serving.api:create_app --factory --port 8000

api-smoke:  ## replay held-out transactions through the API in-process and report latency
	python scripts/api_smoke.py --work-dir .fdm-demo

up:
	docker compose up --build -d postgres mlflow && docker compose run --rm trainer && docker compose up -d api prometheus

down:
	docker compose down
