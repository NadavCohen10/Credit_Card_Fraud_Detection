"""Logistic Regression strategy — linear baseline via the Strategy Pattern."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.models.base_model import BaseModelStrategy


class LogisticRegressionStrategy(BaseModelStrategy):
    """Concrete Strategy: Logistic Regression linear baseline.

    Provides the simplest possible supervised classifier as a lower-bound
    reference.  class_weight='balanced' compensates for the 578:1 class
    imbalance, and max_iter=1000 gives the L-BFGS solver enough budget to
    converge on the 30-dimensional PCA feature space.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="LogisticRegression")
        self.model = LogisticRegression(
            class_weight="balanced",  # inverse-frequency weighting for the fraud minority class
            random_state=random_state,
            max_iter=1000,            # default of 100 is insufficient for this feature space
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the logistic regression classifier."""
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions (0 = valid, 1 = fraud) aligned to X_test's index."""
        predictions = self.model.predict(X_test)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return the full LogisticRegression hyperparameter dict."""
        return self.model.get_params()
