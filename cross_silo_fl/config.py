"""Configuration models for simulation, privacy, and training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PrivacyConfig:
    """Differential privacy settings applied to client model updates."""

    clip_norm: float = 2.0
    noise_multiplier: float = 0.15
    random_seed: int = 13


@dataclass(frozen=True)
class FederatedConfig:
    """Federated training loop settings."""

    rounds: int = 12
    local_epochs: int = 4
    learning_rate: float = 0.08


@dataclass(frozen=True)
class DatasetConfig:
    """Synthetic cross-silo dataset generation settings."""

    num_silos: int = 4
    samples_per_silo: int = 300
    num_features: int = 10
    test_samples: int = 1200
    random_seed: int = 7
