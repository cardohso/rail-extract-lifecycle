.PHONY: setup test lint

setup:
	git submodule update --init
	uv sync --frozen

test:
	uv run --frozen pytest -q

lint:
	uv run --frozen ruff check .
	uv run --frozen ruff format --check .
