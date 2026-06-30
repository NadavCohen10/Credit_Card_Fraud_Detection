"""XGBoost gradient-boosted tree strategy via the Strategy Pattern."""

from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.models.base_model import BaseModelStrategy


class XGBoostStrategy(BaseModelStrategy):
    """Concrete Strategy: XGBoost gradient-boosted decision trees.

    XGBoost does not support class_weight='balanced', so class imbalance is
    addressed through scale_pos_weight, which multiplies the gradient of positive
    (fraud) examples.  The correct value — ratio of negative to positive samples —
    is computed dynamically inside train() so it always reflects the actual split.

    n_jobs=1 is mandatory on macOS: XGBoost and PyTorch both ship their own OpenMP
    runtime; allowing XGBoost to spawn multiple threads causes a segmentation fault
    when both libraries are loaded in the same process.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="XGBoost")
        self.model = XGBClassifier(
            random_state=random_state,
            eval_metric="logloss",  # suppresses the default AUC warning
            n_jobs=1,               # macOS OpenMP collision prevention (see class docstring)
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the XGBoost classifier with dynamically computed scale_pos_weight."""
        neg = (y_train == 0).sum()
        pos = (y_train == 1).sum()
        # scale_pos_weight = neg/pos tells XGBoost how much more to penalise
        # missing a fraud case relative to a false alarm (≈ 578 on this dataset)
        self.model.set_params(scale_pos_weight=neg / pos)
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions (0 = valid, 1 = fraud) aligned to X_test's index."""
        predictions = self.model.predict(X_test)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return the full XGBClassifier hyperparameter dict."""
        return self.model.get_params()
