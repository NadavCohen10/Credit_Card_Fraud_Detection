"""Random Forest strategy — bagging ensemble via the Strategy Pattern."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.models.base_model import BaseModelStrategy


class RandomForestStrategy(BaseModelStrategy):
    """Concrete Strategy: Random Forest classifier.

    Builds an ensemble of decorrelated decision trees through bootstrap
    aggregation (bagging).  class_weight='balanced' automatically up-weights
    the minority (fraud) class so that each tree's split criterion accounts
    for the 578:1 class imbalance without requiring explicit sample reweighting.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="RandomForest")
        self.model = RandomForestClassifier(
            class_weight="balanced",  # inverse-frequency weighting for the fraud minority class
            random_state=random_state,
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the Random Forest on the training data."""
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions (0 = valid, 1 = fraud) aligned to X_test's index."""
        predictions = self.model.predict(X_test)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return the full RandomForestClassifier hyperparameter dict."""
        return self.model.get_params()
