PT ?= pt-cu126
# Test workers, and threads per process: a shared machine runs several suites at once.
N ?= 4
export OMP_NUM_THREADS ?= 2

.PHONY: ci check lint format test test-all test-oldest test-newest install

ci: format lint check test-all

check:
	uv run --extra $(PT) pyright

lint:
	uvx pre-commit run --all-files

format:
	uvx ruff format

test:
	uv run pytest -m "not torch"
	uv run xdoctest robokit

test-all:
	uv run --extra $(PT) --extra mj --extra mjwarp pytest -n $(N) -m "not slow" .
	uv run --extra $(PT) --extra mj xdoctest robokit

# The oldest allowed versions, as PR CI runs them.
test-oldest:
	UV_PROJECT_ENVIRONMENT=.venv-oldest UV_RESOLUTION=lowest-direct uv run --python 3.8 --extra pt-cpu --extra mj --extra mjwarp pytest .

# The newest releases, not the lock's (which holds Newton's mujoco-warp 3.17), as PR CI runs them.
test-newest:
	uv venv -q --allow-existing --python 3.14 .venv-newest
	uv pip install -q --python .venv-newest --upgrade -e ".[pt-cpu,mj,mjwarp]" --group dev
	.venv-newest/bin/pytest -n $(N) -m "not slow" .
	.venv-newest/bin/xdoctest robokit

install:
	uv sync --extra $(PT)
