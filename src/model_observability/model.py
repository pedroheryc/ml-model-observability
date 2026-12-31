"""The churn model that replayed traffic is scored against."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model_observability.data import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    generate_customers,
)

TRAINING_ROWS = 5000
TRAINING_SEED = 42


@dataclass(frozen=True)
class ChurnModel:
    version: str
    pipeline: Pipeline

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Return the churn probability of each row, rounded to 6 decimals."""
        return self.pipeline.predict_proba(features[FEATURES])[:, 1].round(6)


def train_model(n_rows: int = TRAINING_ROWS, seed: int = TRAINING_SEED) -> ChurnModel:
    """Train the baseline on clean synthetic customers.

    Missing numeric values are imputed with the training median, so a null spike in the
    traffic yields plausible but wrong scores instead of errors.
    """
    customers = generate_customers(n_rows, np.random.default_rng(seed))
    preprocess = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                NUMERIC_FEATURES,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bool", "passthrough", BOOLEAN_FEATURES),
        ]
    )
    pipeline = Pipeline(
        [("preprocess", preprocess), ("model", LogisticRegression(max_iter=1000))]
    ).fit(customers[FEATURES], customers[TARGET])
    return ChurnModel(version=f"baseline-n{n_rows}-seed{seed}", pipeline=pipeline)
