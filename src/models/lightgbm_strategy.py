"""LightGBM gradient-boosted tree strategy via the Strategy Pattern."""

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.models.base_model import BaseModelStrategy


class LightGBMStrategy(BaseModelStrategy):
    """Concrete Strategy: LightGBM histogram-based gradient boosting.

    LightGBM's leaf-wise tree growth makes it faster than XGBoost on large
    datasets.  class_weight='balanced' re-weights samples by the inverse of
    their class frequency, compensating for the 578:1 imbalance.

    n_jobs=1 is mandatory on macOS: LightGBM and PyTorch both ship their own
    OpenMP runtime; parallel threads cause a segmentation fault when both
    libraries are loaded in the same process.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="LightGBM")
        self.model = LGBMClassifier(
            class_weight="balanced",  # inverse-frequency weighting for the fraud minority class
            random_state=random_state,
            verbose=-1,               # suppress per-iteration training output
            n_jobs=1,                 # macOS OpenMP collision prevention (see class docstring)
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the LightGBM classifier."""
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions (0 = valid, 1 = fraud) aligned to X_test's index."""
        predictions = self.model.predict(X_test)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return the full LGBMClassifier hyperparameter dict."""
        return self.model.get_params()
