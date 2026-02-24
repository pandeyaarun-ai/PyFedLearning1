# Cross-Silo Federated Learning with Privacy and Encryption

This project is a lightweight Python implementation of **cross-silo federated learning** with:

- **Data privacy** through differential privacy (L2 clipping + Gaussian noise),
- **Encrypted transport** of client model updates via hybrid cryptography (RSA + AES-GCM),
- A simple **federated averaging** coordinator over multiple silos.

## Project structure

```text
cross_silo_fl/
  config.py       # Training, dataset, and privacy configs
  data.py         # Synthetic non-IID cross-silo datasets
  model.py        # NumPy logistic regression model
  privacy.py      # Differential privacy utility
  crypto.py       # RSA/AES-GCM encryption helpers
  client.py       # Silo client training + encrypted updates
  server.py       # Federated server and weighted aggregation
  simulation.py   # End-to-end simulation runner
  cli.py          # Command line interface
tests/
```

## Quick start

### 1) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2) Run simulation

```bash
cross-silo-fl --num-silos 4 --rounds 12 --noise-multiplier 0.15
```

Sample output:

```json
{
  "initial_accuracy": 0.4917,
  "final_accuracy": 0.7925,
  "round_accuracies": [0.63, 0.68, ...],
  "round_max_update_norms": [1.91, 1.57, ...]
}
```

## Notes on privacy and encryption

- Each client trains only on local silo data.
- The model update is clipped and optionally noised locally before leaving the silo.
- Updates are encrypted with the server public key and can only be decrypted by the server private key.
- The server aggregates weighted client updates to update the global model.

## Run tests

```bash
pytest
```
