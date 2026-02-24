"""Federated client (silo) implementation."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .config import PrivacyConfig
from .crypto import EncryptedPayload, encrypt_payload, load_public_key
from .model import LogisticRegressionModel
from .privacy import apply_dp_to_update


def _stable_string_hash(text: str) -> int:
    return sum(ord(char) * (index + 1) for index, char in enumerate(text))


@dataclass
class SiloClient:
    """A single silo that trains locally and sends encrypted model updates."""

    client_id: str
    x_values: np.ndarray
    y_values: np.ndarray
    privacy: PrivacyConfig
    local_epochs: int
    learning_rate: float
    server_public_key: bytes

    def __post_init__(self) -> None:
        seed = self.privacy.random_seed + _stable_string_hash(self.client_id)
        self._rng = np.random.default_rng(seed)
        self._public_key = load_public_key(self.server_public_key)

    @property
    def sample_count(self) -> int:
        return int(self.y_values.shape[0])

    def create_encrypted_update(self, global_model: LogisticRegressionModel) -> EncryptedPayload:
        local_model = global_model.clone()
        initial_vector = local_model.to_vector()
        local_model.local_train(
            x_values=self.x_values,
            y_true=self.y_values,
            epochs=self.local_epochs,
            learning_rate=self.learning_rate,
        )
        raw_update = local_model.to_vector() - initial_vector
        private_update = apply_dp_to_update(raw_update, self.privacy, self._rng)

        payload = {
            "client_id": self.client_id,
            "samples": self.sample_count,
            "update": private_update.tolist(),
        }
        payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return encrypt_payload(payload=payload_bytes, public_key=self._public_key)
