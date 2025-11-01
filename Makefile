
.PHONY: lint type test run etl train evaluate
lint: ; ruff . && ruff format --check .
type: ; mypy src
test: ; pytest
etl: ; python -m ml_base.cli etl --cfg config/config.yaml
train: ; python -m ml_base.cli train --cfg config/config.yaml
evaluate: ; python -m ml_base.cli evaluate --cfg config/config.yaml
run: etl train evaluate
