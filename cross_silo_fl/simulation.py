"""End-to-end cross-silo federated learning simulation."""

from __future__ import annotations

from dataclasses import dataclass

from .client import SiloClient
from .config import DatasetConfig, FederatedConfig, PrivacyConfig
from .data import make_cross_silo_datasets
from .server import FederatedServer


@dataclass(frozen=True)
class SimulationResult:
    initial_accuracy: float
    final_accuracy: float
    round_accuracies: list[float]
    round_max_update_norms: list[float]


def run_simulation(
    dataset_config: DatasetConfig | None = None,
    federated_config: FederatedConfig | None = None,
    privacy_config: PrivacyConfig | None = None,
) -> SimulationResult:
    dataset_config = dataset_config or DatasetConfig()
    federated_config = federated_config or FederatedConfig()
    privacy_config = privacy_config or PrivacyConfig()

    silo_datasets, (test_x, test_y) = make_cross_silo_datasets(dataset_config)
    server = FederatedServer(num_features=dataset_config.num_features)
    clients = [
        SiloClient(
            client_id=f"silo-{index}",
            x_values=silo_data[0],
            y_values=silo_data[1],
            privacy=privacy_config,
            local_epochs=federated_config.local_epochs,
            learning_rate=federated_config.learning_rate,
            server_public_key=server.public_key_bytes,
        )
        for index, silo_data in enumerate(silo_datasets)
    ]

    initial_accuracy = server.model.accuracy(test_x, test_y)
    round_accuracies: list[float] = []
    round_max_update_norms: list[float] = []

    for _ in range(federated_config.rounds):
        round_metrics = server.run_round(clients)
        round_accuracies.append(server.model.accuracy(test_x, test_y))
        round_max_update_norms.append(round_metrics["max_client_update_norm"])

    return SimulationResult(
        initial_accuracy=initial_accuracy,
        final_accuracy=round_accuracies[-1] if round_accuracies else initial_accuracy,
        round_accuracies=round_accuracies,
        round_max_update_norms=round_max_update_norms,
    )
