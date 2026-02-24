"""CLI entrypoint for the cross-silo federated learning simulation."""

from __future__ import annotations

import argparse
import json

from .config import DatasetConfig, FederatedConfig, PrivacyConfig
from .simulation import run_simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-silo federated learning with DP and encrypted updates."
    )
    parser.add_argument("--num-silos", type=int, default=4)
    parser.add_argument("--samples-per-silo", type=int, default=300)
    parser.add_argument("--num-features", type=int, default=10)
    parser.add_argument("--test-samples", type=int, default=1200)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--local-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--clip-norm", type=float, default=2.0)
    parser.add_argument("--noise-multiplier", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_config = DatasetConfig(
        num_silos=args.num_silos,
        samples_per_silo=args.samples_per_silo,
        num_features=args.num_features,
        test_samples=args.test_samples,
        random_seed=args.seed,
    )
    federated_config = FederatedConfig(
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
    )
    privacy_config = PrivacyConfig(
        clip_norm=args.clip_norm,
        noise_multiplier=args.noise_multiplier,
        random_seed=args.seed,
    )

    result = run_simulation(
        dataset_config=dataset_config,
        federated_config=federated_config,
        privacy_config=privacy_config,
    )
    payload = {
        "initial_accuracy": round(result.initial_accuracy, 4),
        "final_accuracy": round(result.final_accuracy, 4),
        "round_accuracies": [round(value, 4) for value in result.round_accuracies],
        "round_max_update_norms": [round(value, 4) for value in result.round_max_update_norms],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
