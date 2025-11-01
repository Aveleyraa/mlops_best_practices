from __future__ import annotations

import polars as pl


def read_raw_csv(path: str) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=10000)


def basic_clean(df: pl.DataFrame) -> pl.DataFrame:
    # Drop null-heavy columns and rows with null in target
    if "y" in df.columns:
        df = df.drop_nulls(["y"])
    # Example: clip numeric columns
    numeric_cols = [c for c, t in zip(df.columns, df.dtypes, strict=False) if t.is_numeric()]
    for c in numeric_cols:
        df = df.with_columns(pl.col(c).clip(lower=-1e9, upper=1e9).alias(c))  # type: ignore[call-arg]
    return df


def feature_engineering(df: pl.DataFrame) -> pl.DataFrame:
    # Example features
    out = df.with_columns(
        [
            (pl.col("f1") * pl.col("f2")).alias("f1_f2"),
            (pl.col("f3") ** 2).alias("f3_sq"),
        ]
    )
    return out


def select_features(df: pl.DataFrame, target: str) -> pl.DataFrame:
    keep = [c for c in df.columns if c != target]
    return df.select(keep + [target])


def write_parquet(df: pl.DataFrame, path: str) -> None:
    df.write_parquet(path, compression="zstd")


def run_etl(raw_csv: str, out_parquet: str, target: str) -> None:
    df = read_raw_csv(raw_csv)
    df = basic_clean(df)
    df = feature_engineering(df)
    df = select_features(df, target=target)
    write_parquet(df, out_parquet)
