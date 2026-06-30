from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.models.base_model import BaseModelStrategy


class CatBoostStrategy(BaseModelStrategy):
    """Symmetric gradient boosting via Yandex CatBoost.

    CatBoost uses oblivious (symmetric) decision trees and ordered boosting to
    reduce prediction shift and overfitting, often achieving strong results with
    minimal hyperparameter tuning.
    """

    def __init__(self, random_seed: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="CatBoost")
        self.model = CatBoostClassifier(
            auto_class_weights="Balanced",  # inverse-frequency class weighting
            random_seed=random_seed,
            verbose=0,                      # suppress per-iteration training logs
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the CatBoost classifier."""
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions aligned to X_test's index."""
        predictions = self.model.predict(X_test).flatten().astype(int)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return key CatBoost hyperparameters."""
        p = self.model.get_params()
        return {k: p[k] for k in ("iterations", "learning_rate", "depth",
                                   "auto_class_weights", "random_seed")
                if k in p}
