from cross_silo_fl.config import DatasetConfig, FederatedConfig, PrivacyConfig
from cross_silo_fl.simulation import run_simulation


def test_simulation_improves_accuracy_with_low_noise() -> None:
    dataset = DatasetConfig(
        num_silos=3,
        samples_per_silo=250,
        num_features=8,
        test_samples=600,
        random_seed=9,
    )
    federated = FederatedConfig(rounds=8, local_epochs=5, learning_rate=0.12)
    privacy = PrivacyConfig(clip_norm=4.0, noise_multiplier=0.0, random_seed=9)

    result = run_simulation(dataset, federated, privacy)

    assert len(result.round_accuracies) == federated.rounds
    assert len(result.round_max_update_norms) == federated.rounds
    assert result.final_accuracy >= result.initial_accuracy + 0.05
