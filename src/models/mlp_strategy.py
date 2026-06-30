"""Multi-Layer Perceptron strategy via the Strategy Pattern."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from src.models.base_model import BaseModelStrategy


class MLPStrategy(BaseModelStrategy):
    """Concrete Strategy: scikit-learn Multi-Layer Perceptron.

    A two-hidden-layer feed-forward network (100 → 50 → output).
    MLPClassifier does not support class_weight, so class imbalance is
    partially compensated through its role as a diverse base estimator inside
    StackingStrategy.  As a standalone model it serves as a deep-learning
    reference without the complexity of PyTorch.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="MLP")
        self.model = MLPClassifier(
            hidden_layer_sizes=(100, 50),   # two hidden layers: 100 then 50 neurons
            random_state=random_state,
            max_iter=500,                   # default 200 is too low to converge on 30 features
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the MLP classifier."""
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions (0 = valid, 1 = fraud) aligned to X_test's index."""
        predictions = self.model.predict(X_test)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return the full MLPClassifier hyperparameter dict."""
        return self.model.get_params()
