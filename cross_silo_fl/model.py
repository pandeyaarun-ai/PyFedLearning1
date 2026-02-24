"""Simple NumPy logistic regression model used for federated learning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass
class LogisticRegressionModel:
    """A lightweight binary logistic regression model."""

    weights: np.ndarray
    bias: float = 0.0

    @classmethod
    def initialize(cls, num_features: int) -> "LogisticRegressionModel":
        return cls(weights=np.zeros(num_features, dtype=np.float64), bias=0.0)

    def clone(self) -> "LogisticRegressionModel":
        return LogisticRegressionModel(self.weights.copy(), float(self.bias))

    def to_vector(self) -> np.ndarray:
        return np.concatenate([self.weights, np.array([self.bias], dtype=np.float64)])

    def load_vector(self, vector: np.ndarray) -> None:
        self.weights = vector[:-1].astype(np.float64, copy=True)
        self.bias = float(vector[-1])

    def predict_proba(self, x_values: np.ndarray) -> np.ndarray:
        return sigmoid(x_values @ self.weights + self.bias)

    def predict(self, x_values: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x_values) >= threshold).astype(np.float64)

    def accuracy(self, x_values: np.ndarray, y_true: np.ndarray) -> float:
        predictions = self.predict(x_values)
        return float(np.mean(predictions == y_true))

    def local_train(
        self,
        x_values: np.ndarray,
        y_true: np.ndarray,
        epochs: int,
        learning_rate: float,
    ) -> None:
        samples = x_values.shape[0]
        for _ in range(epochs):
            probabilities = self.predict_proba(x_values)
            error = probabilities - y_true
            grad_w = (x_values.T @ error) / samples
            grad_b = float(np.mean(error))
            self.weights -= learning_rate * grad_w
            self.bias -= learning_rate * grad_b
