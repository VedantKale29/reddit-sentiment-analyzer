# ─────────────────────────────────────────────────────────────────────────────
# Reddit Sentiment Analyzer — Makefile
# Usage: make <target>
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: help install dev test test-cov lint format clean docker-build docker-up docker-down

PYTHON  := python3
VENV    := venv
PIP     := $(VENV)/bin/pip
PYTEST  := $(VENV)/bin/pytest
STREAMLIT := $(VENV)/bin/streamlit

help:           ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:        ## Create venv and install all dependencies
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "\n✅  Setup complete. Run 'make dev' to start the app."

env:            ## Copy .env.example to .env (run once after install)
	@test -f .env || (cp .env.example .env && echo "✅  .env created — add your Reddit credentials.")

dev: env        ## Start the Streamlit development server
	$(STREAMLIT) run app.py

test:           ## Run all unit tests
	$(PYTEST) tests/ -v --tb=short

test-cov:       ## Run tests with coverage report
	$(PYTEST) tests/ -v --tb=short --cov=src --cov-report=term-missing --cov-report=html
	@echo "\nHTML coverage report: htmlcov/index.html"

test-fast:      ## Run only fast tests (skip model loading)
	$(PYTEST) tests/test_utils.py tests/test_visualizations.py tests/test_topic_modeler.py -v

lint:           ## Check code style with flake8
	$(VENV)/bin/flake8 src/ app.py pages/ --max-line-length=120 --ignore=E501,W503

format:         ## Auto-format code with black
	$(VENV)/bin/black src/ app.py pages/ tests/

clean:          ## Remove caches, compiled files, coverage artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage

# ─── Docker targets ───────────────────────────────────────────────────────────

docker-build:   ## Build the Docker image
	docker build -t reddit-sentiment .

docker-up:      ## Start the app with Docker Compose
	docker-compose up --build -d
	@echo "\n🚀 App running at http://localhost:8501"

docker-down:    ## Stop Docker Compose services
	docker-compose down

docker-logs:    ## Tail Docker container logs
	docker-compose logs -f app