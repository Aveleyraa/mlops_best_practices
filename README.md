
# ML Repo Base (Python)

A minimal, production‑style scaffold to practice **clean code**, **typing**, **testing**, and **reproducible ML**.

## Features
- `src/` layout with typed modules
- Typer CLI: `etl`, `train`, `evaluate`
- Parquet-first I/O (Polars/Arrow)
- Reproducible seeds & fast tests (pytest + coverage)
- Pre-commit: ruff (lint+format) + mypy
- Makefile targets: `lint`, `type`, `test`, `run`
- Example synthetic dataset + baseline model (scikit-learn)

## Quickstart
```bash
# 1) Create/activate a virtualenv (recommended)
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install dev deps
pip install -U pip
pip install -e .[dev]

# 3) (Optional) Install pre-commit hooks
pre-commit install

# 4) Generate synthetic data
python scripts/gen_synth_data.py

# 5) Run pipeline (ETL -> Train -> Evaluate)
python -m ml_base.cli etl --cfg config/config.yaml
python -m ml_base.cli train --cfg config/config.yaml
python -m ml_base.cli evaluate --cfg config/config.yaml

# or
make run
```

## Structure
```
.
├─ pyproject.toml
├─ src/ml_base/
│  ├─ cli.py          # Typer app (etl/train/evaluate)
│  ├─ etl.py          # Polars transforms
│  ├─ training.py     # Model train/eval (sklearn)
│  └─ utils.py        # Seeds, I/O helpers, typing
├─ config/config.yaml
├─ data/
│  ├─ raw/            # raw CSV from scripts/gen_synth_data.py
│  └─ processed/      # parquet after ETL
├─ models/
├─ tests/
│  ├─ test_etl.py
│  └─ test_training.py
└─ scripts/
   ├─ gen_synth_data.py
   └─ run_pipeline.sh
```

## What to practice
- Refactor ETL transforms into smaller pure functions
- Add `hypothesis` property tests
- Replace pandas code with Polars & compare perf
- Add new CLI commands, configs (e.g., model/hyperparams)
- Document trade-offs in `DECISIONS.md`

## Notes
- Default config writes to `data/processed/` (parquet) and `models/`.
- Keep runs deterministic using `set_seeds()`.
