# Development and release tasks for vcbot.
#
# `uv` is only needed to create the environment and to build; once the project
# is installed the console script and the tests run from .venv directly.

PYTHON   ?= .venv/bin/python
UV       ?= uv
PYVER    ?= 3.13
DIST_DIR ?= dist

.DEFAULT_GOAL := help
.PHONY: help venv install install-cuda install-rocm test lint format build build-rocm legacy check clean

help: ## Show the available targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

venv: ## Create .venv if it does not exist yet
	@test -x $(PYTHON) || $(UV) venv .venv --python $(PYVER)

install: venv ## Editable install with build and lint tools
	$(UV) pip install --python $(PYTHON) -e ".[dev]"

install-cuda: venv ## Editable install including the CUDA wheel set
	$(UV) pip install --python $(PYTHON) -e ".[dev,cuda]"

install-rocm: ## Editable install with ROCm PyTorch on Linux x86-64
	UV="$(UV)" PYVER="$(PYVER)" sh packaging/install-rocm.sh --editable

test: install ## Run the test suite
	$(PYTHON) -m unittest discover -s tests

lint: install ## Check formatting and lint rules
	$(PYTHON) -m ruff check vcbot tests setup.py

format: install ## Apply the lint fixes that are safe
	$(PYTHON) -m ruff check --fix vcbot tests setup.py

build: clean ## Build the sdist and wheel into dist/
	$(UV) build

build-rocm: ## Build the sdist, wheel and Linux x86-64 ROCm bundle into dist/
	$(UV) build --out-dir "$(DIST_DIR)"
	version=$$(python3 -c 'import vcbot; print(vcbot.__version__)') && \
		python3 -m zipfile -c "$(DIST_DIR)/vcbot-$$version-rocm-linux-x86_64.zip" \
			"$(DIST_DIR)/vcbot-$$version-py3-none-any.whl" packaging/install-rocm.sh

legacy: install ## Verify setup.py reports the same name and version as pyproject.toml
	@test "$$($(PYTHON) setup.py --version 2>/dev/null)" = "$$($(PYTHON) -c 'import vcbot; print(vcbot.__version__)')" \
		&& echo "setup.py version: $$($(PYTHON) setup.py --version 2>/dev/null)"
	@test "$$($(PYTHON) setup.py --name 2>/dev/null)" = "vcbot" \
		&& echo "setup.py name: $$($(PYTHON) setup.py --name 2>/dev/null)"

check: build legacy ## Install the wheel in a scratch environment and run the entry point
	$(UV) venv .build-venv --python $(PYVER)
	$(UV) pip install --python .build-venv/bin/python --no-deps dist/*.whl
	.build-venv/bin/vcbot --version
	.build-venv/bin/vcbot --help > /dev/null
	rm -rf .build-venv

clean: ## Remove build artefacts and caches
	rm -rf dist build .ruff_cache .build-venv *.egg-info
	find . -path ./.venv -prune -o -name __pycache__ -type d -prune -exec rm -rf {} +
