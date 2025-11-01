
# Architectural decisions (ADR-lite)
- Parquet/Arrow as default storage for processed data (space/time efficient).
- Typer for CLI to make steps composable and testable.
- Scikit-learn baseline to keep dependencies light and deterministic.
- Polars for ETL to encourage vectorized, fast transforms.
