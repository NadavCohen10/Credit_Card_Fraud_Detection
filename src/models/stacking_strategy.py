"""Stacking meta-ensemble strategy via the Strategy Pattern."""

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.models.base_model import BaseModelStrategy


class StackingStrategy(BaseModelStrategy):
    """Concrete Strategy: Stacking meta-ensemble with five diverse base learners.

    Architecture:
        Base level  — five heterogeneous classifiers trained via 5-fold CV:
                      RandomForest, XGBoost, LightGBM, MLP, CatBoost.
        Meta level  — Logistic Regression trained on the out-of-fold predictions
                      produced by the base learners.

    The diversity of the base estimators (bagging, boosting ×3, neural net)
    reduces correlation between errors, which is the key requirement for
    an effective stacking ensemble.

    Thread-safety on macOS:
        XGBoost, LightGBM, CatBoost, and PyTorch all ship their own copy of
        the OpenMP runtime.  When more than one is loaded in the same process,
        macOS raises a segmentation fault on the first parallel operation.
        n_jobs=1 / thread_count=1 on every estimator, plus n_jobs=1 on the
        StackingClassifier itself (which controls CV parallelism), prevents this.
    """

    def __init__(self, random_state: int = 42, **kwargs: Any) -> None:
        super().__init__(model_name="Stacking")

        base_estimators = [
            ("random_forest", RandomForestClassifier(
                class_weight="balanced",
                n_estimators=100,
                random_state=random_state,
            )),
            ("xgboost", XGBClassifier(
                # scale_pos_weight is set dynamically in train() from y_train
                n_estimators=100,
                random_state=random_state,
                eval_metric="logloss",
                n_jobs=1,               # avoid OpenMP conflict with PyTorch on macOS
            )),
            ("lightgbm", LGBMClassifier(
                class_weight="balanced",
                n_estimators=100,
                random_state=random_state,
                verbose=-1,
                n_jobs=1,               # avoid OpenMP conflict with PyTorch on macOS
            )),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=random_state,
            )),
            ("catboost", CatBoostClassifier(
                auto_class_weights="Balanced",
                random_seed=random_state,
                verbose=0,
                thread_count=1,         # avoid OpenMP conflict with PyTorch on macOS
            )),
        ]

        self.model = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(random_state=random_state),
            cv=5,
            passthrough=False,
            n_jobs=1,           # prevent parallel CV from triggering OpenMP collision
            **kwargs,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Fit the stacking ensemble.

        Dynamically sets scale_pos_weight on the XGBoost base estimator before
        fitting so it handles the class imbalance consistently with XGBoostStrategy.
        """
        neg = (y_train == 0).sum()
        pos = (y_train == 1).sum()
        self.model.set_params(xgboost__scale_pos_weight=neg / pos)
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return binary class predictions aligned to X_test's index."""
        predictions = self.model.predict(X_test)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return class-probability matrix of shape (n_samples, 2)."""
        return self.model.predict_proba(X_test)

    def get_params(self) -> dict[str, Any]:
        """Return the full StackingClassifier hyperparameter dict."""
        return self.model.get_params()
