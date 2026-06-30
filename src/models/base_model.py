"""Strategy Pattern base class for all fraud-detection models.

Every concrete model (RandomForest, XGBoost, etc.) inherits from
BaseModelStrategy and must implement the four abstract methods below.
This enforces a uniform interface so the training loop in main.py can
iterate over heterogeneous models without any model-specific branching.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict

import pandas as pd


class BaseModelStrategy(ABC):
    """Abstract base class defining the Strategy Pattern interface.

    All concrete model strategies must implement train, predict,
    predict_proba, and get_params.  The model_name attribute is used
    for labelling plots and results tables.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.model = None  # set by each concrete subclass __init__

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the model on the training data."""

    @abstractmethod
    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary predictions (0 = valid, 1 = fraud) as a pd.Series."""

    @abstractmethod
    def predict_proba(self, X_test: pd.DataFrame):
        """Return class-probability matrix of shape (n_samples, 2)."""

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Return a dict of the model's key hyperparameters."""
