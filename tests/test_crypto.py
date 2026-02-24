import numpy as np

from cross_silo_fl.config import PrivacyConfig
from cross_silo_fl.crypto import decrypt_payload, encrypt_payload, generate_rsa_keypair
from cross_silo_fl.privacy import apply_dp_to_update


def test_hybrid_encryption_round_trip() -> None:
    private_key, public_key = generate_rsa_keypair()
    plaintext = b'{"client_id":"silo-0","samples":300,"update":[0.1,-0.2]}'

    encrypted = encrypt_payload(plaintext, public_key)
    merged_encrypted_bytes = encrypted.encrypted_key + encrypted.nonce + encrypted.ciphertext

    assert plaintext not in merged_encrypted_bytes
    assert decrypt_payload(encrypted, private_key) == plaintext


def test_differential_privacy_clips_update_without_noise() -> None:
    privacy = PrivacyConfig(clip_norm=1.5, noise_multiplier=0.0, random_seed=11)
    update = np.array([3.0, 4.0, 0.0], dtype=np.float64)
    clipped = apply_dp_to_update(update, privacy, np.random.default_rng(privacy.random_seed))

    assert np.isclose(np.linalg.norm(clipped), 1.5, atol=1e-8)
