"""Federated server that aggregates encrypted client updates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .client import SiloClient
from .crypto import (
    EncryptedPayload,
    decrypt_payload,
    generate_rsa_keypair,
    serialize_public_key,
)
from .model import LogisticRegressionModel


@dataclass
class FederatedServer:
    """Coordinates rounds and keeps the global model."""

    num_features: int
    model: LogisticRegressionModel = field(init=False)
    public_key_bytes: bytes = field(init=False)
    decrypted_updates: list[dict[str, object]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.model = LogisticRegressionModel.initialize(self.num_features)
        self._private_key, public_key = generate_rsa_keypair()
        self.public_key_bytes = serialize_public_key(public_key)

    def _decrypt_update(self, payload: EncryptedPayload) -> dict[str, object]:
        decoded = decrypt_payload(payload, self._private_key).decode("utf-8")
        update_dict = json.loads(decoded)
        update_dict["update"] = np.asarray(update_dict["update"], dtype=np.float64)
        return update_dict

    def run_round(self, clients: list[SiloClient]) -> dict[str, float]:
        encrypted_updates = [client.create_encrypted_update(self.model) for client in clients]
        self.decrypted_updates = [self._decrypt_update(payload) for payload in encrypted_updates]

        total_samples = sum(int(update["samples"]) for update in self.decrypted_updates)
        if total_samples == 0:
            raise ValueError("Cannot aggregate updates with zero samples.")

        aggregated = np.zeros(self.num_features + 1, dtype=np.float64)
        update_norms: list[float] = []
        for update in self.decrypted_updates:
            weight = float(int(update["samples"])) / float(total_samples)
            update_vector = np.asarray(update["update"], dtype=np.float64)
            aggregated += weight * update_vector
            update_norms.append(float(np.linalg.norm(update_vector)))

        current_vector = self.model.to_vector()
        self.model.load_vector(current_vector + aggregated)
        return {
            "mean_client_update_norm": float(np.mean(update_norms)),
            "max_client_update_norm": float(np.max(update_norms)),
        }
