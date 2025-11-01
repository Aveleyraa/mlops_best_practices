#!/usr/bin/env bash
set -euo pipefail
python -m ml_base.cli etl --cfg config/config.yaml
python -m ml_base.cli train --cfg config/config.yaml
python -m ml_base.cli evaluate --cfg config/config.yaml
