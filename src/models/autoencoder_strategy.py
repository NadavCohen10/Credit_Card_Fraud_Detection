from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.base_model import BaseModelStrategy


class _Autoencoder(nn.Module):
    """Symmetric autoencoder: 30 → 14 → 7 → 14 → 30."""

    def __init__(self, input_dim: int = 30) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 14),
            nn.ReLU(),
            nn.Linear(14, 7),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(7, 14),
            nn.ReLU(),
            nn.Linear(14, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderStrategy(BaseModelStrategy):
    """Semi-supervised anomaly detector.

    Trained exclusively on normal (Class 0) transactions. At inference time,
    fraudulent transactions are expected to produce higher reconstruction errors
    because the network never learned to reconstruct their unusual patterns.
    """

    THRESHOLD_PERCENTILE = 98   # controls sensitivity; raise to reduce false positives

    def __init__(
        self,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name="Autoencoder")
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.threshold_: float = 0.0
        self._error_max: float = 1.0    # used to normalise errors to [0, 1]
        self.model = _Autoencoder()

        torch.manual_seed(random_state)

    # ------------------------------------------------------------------
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs: Any) -> None:
        """Train on valid-only transactions; set reconstruction-error threshold."""
        # Keep only Class-0 (valid) rows
        valid_mask = y_train == 0
        X_valid = X_train[valid_mask].values.astype(np.float32)

        tensor = torch.tensor(X_valid)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=self.batch_size,
            shuffle=True,
        )

        criterion = nn.MSELoss()
        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimiser.zero_grad()
                reconstructed = self.model(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * len(batch)
            avg_loss = epoch_loss / len(X_valid)
            print(f"    Epoch {epoch:02d}/{self.epochs}  —  avg MSE loss: {avg_loss:.6f}")

        # Compute per-sample reconstruction errors on the training (valid-only) set
        errors = self._reconstruction_errors(X_valid)
        self.threshold_ = float(np.percentile(errors, self.THRESHOLD_PERCENTILE))
        self._error_max = float(errors.max())
        print(
            f"    Threshold (p{self.THRESHOLD_PERCENTILE}): {self.threshold_:.6f}  "
            f"| Max error: {self._error_max:.6f}"
        )

    # ------------------------------------------------------------------
    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """Return 1 (Fraud) where reconstruction error exceeds threshold, else 0."""
        errors = self._reconstruction_errors(X_test.values.astype(np.float32))
        predictions = (errors > self.threshold_).astype(int)
        return pd.Series(predictions, index=X_test.index, name="predicted_class")

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """Return fraud probability proxy derived from normalised reconstruction error.

        Error is clipped to [0, _error_max] and scaled to [0, 1], then stacked
        as a (n_samples, 2) array matching sklearn convention.
        """
        errors = self._reconstruction_errors(X_test.values.astype(np.float32))
        fraud_prob = np.clip(errors / max(self._error_max, 1e-9), 0.0, 1.0)
        valid_prob = 1.0 - fraud_prob
        return np.column_stack([valid_prob, fraud_prob])

    def get_params(self) -> dict[str, Any]:
        return {
            "epochs":       self.epochs,
            "batch_size":   self.batch_size,
            "lr":           self.lr,
            "random_state": self.random_state,
            "threshold_percentile": self.THRESHOLD_PERCENTILE,
        }

    # ------------------------------------------------------------------
    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Per-sample mean squared reconstruction error (no gradient tracking)."""
        self.model.eval()
        with torch.no_grad():
            tensor = torch.tensor(X.astype(np.float32))
            reconstructed = self.model(tensor)
            errors = ((tensor - reconstructed) ** 2).mean(dim=1).numpy()
        return errors
