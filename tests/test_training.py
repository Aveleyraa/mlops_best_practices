from pathlib import Path

import polars as pl

from ml_base.training import train_evaluate


def test_train_evaluate(tmp_path: Path) -> None:
    # Minimal synthetic features parquet
    df = pl.DataFrame(
        {
            "f1": [0, 1, 0, 1, 0, 1, 0, 1],
            "f2": [1, 0, 1, 0, 1, 0, 1, 0],
            "f3": [0.2, 0.1, 0.3, 0.8, 0.5, 0.4, 0.6, 0.7],
            "y": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    feat = tmp_path / "features.parquet"
    df.write_parquet(str(feat))

    model_path = tmp_path / "model.joblib"
    res = train_evaluate(
        features_parquet=str(feat),
        model_path=str(model_path),
        target="y",
        test_size=0.25,
        random_state=42,
        model_name="LogisticRegression",
        cfg={"rf": {"n_estimators": 10, "max_depth": 3}, "logreg": {"C": 1.0, "max_iter": 100}},
    )
    assert model_path.exists()
    assert 0.0 <= res.acc <= 1.0
    assert 0.0 <= res.f1 <= 1.0
