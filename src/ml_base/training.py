from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import polars as pl
from numpy.typing import NDArray  # ← y esto
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class TrainResult:
    model_path: Path
    acc: float
    f1: float


def load_features(path: str, target: str) -> tuple[pd.DataFrame, NDArray[Any], list[str]]:
    df = pl.read_parquet(path)
    y = df[target].to_numpy()
    X_df = df.drop([target])
    feature_names = X_df.columns
    return X_df.to_pandas(), y, feature_names


def build_pipeline(X: pd.DataFrame, model_name: str, cfg: dict) -> Pipeline:
    # Split numeric/categorical
    num_cols = X.select_dtypes(include=["number"]).columns
    cat_cols = list(set(X.columns) - set(num_cols))

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=False), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ]
    )

    if model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=cfg["rf"]["n_estimators"],
            max_depth=cfg["rf"]["max_depth"],
            random_state=cfg["random_state"],
            n_jobs=-1,
        )
    elif model_name == "LogisticRegression":
        model = LogisticRegression(
            C=cfg["logreg"]["C"],
            max_iter=cfg["logreg"]["max_iter"],
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(steps=[("pre", pre), ("model", model)])


def train_evaluate(
    features_parquet: str,
    model_path: str,
    target: str,
    test_size: float,
    random_state: int,
    model_name: str,
    cfg: dict,
) -> TrainResult:
    X, y, _ = load_features(features_parquet, target=target)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = build_pipeline(
        Xtr,
        model_name=model_name,
        cfg={"rf": cfg["rf"], "logreg": cfg["logreg"], "random_state": random_state},
    )
    pipe.fit(Xtr, ytr)

    preds = pipe.predict(Xte)
    acc = float(accuracy_score(yte, preds))
    f1 = float(f1_score(yte, preds))

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    return TrainResult(model_path=Path(model_path), acc=acc, f1=f1)
