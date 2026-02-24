"""Differential privacy helpers for client updates."""

from __future__ import annotations

import numpy as np

from .config import PrivacyConfig


def apply_dp_to_update(
    update: np.ndarray,
    privacy: PrivacyConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Clip an update to an L2 norm and then add Gaussian noise."""
    update_norm = float(np.linalg.norm(update))
    if update_norm == 0.0:
        clipped = update.copy()
    else:
        clip_scale = min(1.0, privacy.clip_norm / (update_norm + 1e-12))
        clipped = update * clip_scale

    if privacy.noise_multiplier <= 0.0:
        return clipped

    noise_std = privacy.noise_multiplier * privacy.clip_norm
    noise = rng.normal(0.0, noise_std, size=update.shape)
    return clipped + noise
