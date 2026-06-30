from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.models.base_model import BaseModelStrategy


class IsolationForestStrategy(BaseModelStrategy):
    """Tree-based anomaly detector using Isolation Forest.

    Fraud transactions are expected to be isolated in fewer splits than normal
    transactions, yielding a lower anomaly score. No class labels are used during
    training; the contamination parameter encodes our prior on the fraud rate.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="IsolationForest")
        self.model = IsolationForest(
            contamination=0.0017,   # known fraud rate ≈ 0.17%
            random_state=random_state,
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit Isolation Forest on the full training set (unsupervised; y_train is ignored)."""
        self.model.fit(X_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary predictions: 1 (Fraud) where IsolationForest returns -1, else 0.

        IsolationForest convention: -1 = outlier (fraud), +1 = inlier (valid).
        """
        raw = self.model.predict(X_test)              # array of -1 / +1
        predictions = np.where(raw == -1, 1, 0)       # map to 1=Fraud, 0=Valid
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return a (n_samples, 2) fraud-probability proxy from the decision function.

        decision_function returns higher scores for inliers. We negate and
        min-max normalise to produce a fraud probability in [0, 1].
        """
        scores = self.model.decision_function(X_test)  # higher = more normal
        fraud_score = -scores                           # higher = more anomalous
        lo, hi = fraud_score.min(), fraud_score.max()
        if hi > lo:
            fraud_prob = (fraud_score - lo) / (hi - lo)
        else:
            fraud_prob = np.zeros_like(fraud_score)
        valid_prob = 1.0 - fraud_prob
        return np.column_stack([valid_prob, fraud_prob])

    def get_params(self) -> dict[str, Any]:
        """Return the full IsolationForest hyperparameter dict."""
        return self.model.get_params()
