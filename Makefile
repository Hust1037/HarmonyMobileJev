.PHONY: help install install-dev test test-unit test-integration benchmark lint typecheck check clean

PYTHON ?= python3

help:
	@echo "HarmonyMobileJev Engineering Commands:"
	@echo "  make install          Install package in editable mode"
	@echo "  make install-dev      Install package with dev dependencies (pytest, ruff, mypy)"
	@echo "  make test             Run full unit + integration + benchmark test suite"
	@echo "  make test-unit        Run fast unit tests only"
	@echo "  make test-integration Run integration tests only"
	@echo "  make benchmark        Run 5-archetype generalization benchmark suite"
	@echo "  make lint             Run ruff static analysis"
	@echo "  make typecheck        Run mypy static type checking"
	@echo "  make check            Run lint + typecheck + full test suite"
	@echo "  make clean            Remove build caches and temporary artifacts"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

test-unit:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests/unit -v

test-integration:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests/integration -v

benchmark:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests/benchmark -v

lint:
	ruff check src tests

typecheck:
	mypy

check: lint typecheck test

clean:
	rm -rf build dist .mypy_cache .pytest_cache .ruff_cache src/*.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
