.PHONY: setup test lint demo

setup:
	git submodule update --init
	uv sync --frozen

test:
	uv run --frozen pytest -q

lint:
	uv run --frozen ruff check .
	uv run --frozen ruff format --check .

# The worked example, on its own ledger and database. Runs setup first.
demo: setup
	uv run --frozen lifecycle demo
