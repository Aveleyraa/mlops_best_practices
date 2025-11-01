import polars as pl

from ml_base.etl import feature_engineering, select_features


def test_feature_engineering_shapes() -> None:
    df = pl.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0],
            "f2": [0.5, 1.5, 2.5],
            "f3": [2.0, 0.0, 1.0],
            "y": [0, 1, 0],
        }
    )
    df2 = feature_engineering(df)
    assert "f1_f2" in df2.columns and "f3_sq" in df2.columns
    df3 = select_features(df2, target="y")
    assert "y" in df3.columns
