from typing import Any

import numpy as np
import pandas as pd
from pytorch_tabnet.tab_model import TabNetClassifier

from src.models.base_model import BaseModelStrategy


class TabNetStrategy(BaseModelStrategy):
    """Attention-based deep learning for tabular data via Google's TabNet.

    TabNet uses sequential attention to select which features to reason from at
    each decision step, providing built-in interpretability alongside strong
    predictive performance on tabular data.
    """

    def __init__(self, seed: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="TabNet")
        self.seed = seed
        self._init_kwargs = kwargs
        self.model = TabNetClassifier(seed=seed, verbose=0, **kwargs)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit TabNet. Converts DataFrames to numpy; uses weights=1 for auto class balancing."""
        X = X_train.values.astype(np.float32) if isinstance(X_train, pd.DataFrame) else X_train
        y = y_train.values.astype(int) if isinstance(y_train, pd.Series) else y_train

        self.model.fit(
            X_train=X,
            y_train=y,
            max_epochs=10,
            patience=3,
            batch_size=1024,
            virtual_batch_size=128,
            weights=1,          # automatic inverse-frequency class balancing
            drop_last=False,
        )

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions aligned to X_test's index."""
        X = X_test.values.astype(np.float32) if isinstance(X_test, pd.DataFrame) else X_test
        predictions = self.model.predict(X)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        X = X_test.values.astype(np.float32) if isinstance(X_test, pd.DataFrame) else X_test
        return self.model.predict_proba(X)

    def get_params(self) -> dict[str, Any]:
        """Return TabNet hyperparameters."""
        return {
            "seed":             self.seed,
            "n_d":              self.model.n_d,
            "n_a":              self.model.n_a,
            "n_steps":          self.model.n_steps,
            "gamma":            self.model.gamma,
            "lambda_sparse":    self.model.lambda_sparse,
            **self._init_kwargs,
        }
