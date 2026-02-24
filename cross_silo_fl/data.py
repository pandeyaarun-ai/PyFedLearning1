"""Synthetic non-IID data generation for cross-silo federated learning."""

from __future__ import annotations

import numpy as np

from .config import DatasetConfig
from .model import sigmoid


def make_cross_silo_datasets(
    dataset_config: DatasetConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Build per-silo training datasets and a shared hold-out test set."""
    rng = np.random.default_rng(dataset_config.random_seed)
    base_weights = rng.normal(0.0, 1.0, size=dataset_config.num_features)
    base_bias = float(rng.normal(0.0, 0.5))

    silo_datasets: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(dataset_config.num_silos):
        feature_shift = rng.normal(0.0, 0.35, size=dataset_config.num_features)
        bias_shift = float(rng.normal(0.0, 0.7))

        x_values = rng.normal(
            0.0,
            1.0,
            size=(dataset_config.samples_per_silo, dataset_config.num_features),
        )
        logits = x_values @ (base_weights + feature_shift) + base_bias + bias_shift
        probabilities = sigmoid(logits)
        y_values = rng.binomial(1, probabilities).astype(np.float64)
        silo_datasets.append((x_values.astype(np.float64), y_values))

    test_x = rng.normal(0.0, 1.0, size=(dataset_config.test_samples, dataset_config.num_features))
    test_logits = test_x @ base_weights + base_bias
    test_y = rng.binomial(1, sigmoid(test_logits)).astype(np.float64)
    return silo_datasets, (test_x.astype(np.float64), test_y)
