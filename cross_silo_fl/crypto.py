"""Hybrid encryption primitives for secure transport of model updates."""

import base64
import os
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


@dataclass(frozen=True)
class EncryptedPayload:
    """Container for hybrid-encrypted bytes."""

    encrypted_key: bytes
    nonce: bytes
    ciphertext: bytes

    def to_dict(self) -> dict[str, str]:
        return {
            "encrypted_key": base64.b64encode(self.encrypted_key).decode("utf-8"),
            "nonce": base64.b64encode(self.nonce).decode("utf-8"),
            "ciphertext": base64.b64encode(self.ciphertext).decode("utf-8"),
        }

    @classmethod
    def from_dict(cls, payload_dict: dict[str, str]) -> "EncryptedPayload":
        return cls(
            encrypted_key=base64.b64decode(payload_dict["encrypted_key"]),
            nonce=base64.b64decode(payload_dict["nonce"]),
            ciphertext=base64.b64decode(payload_dict["ciphertext"]),
        )


def generate_rsa_keypair() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


def serialize_public_key(public_key: rsa.RSAPublicKey) -> bytes:
    return public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def load_public_key(public_key_bytes: bytes) -> rsa.RSAPublicKey:
    public_key = serialization.load_pem_public_key(public_key_bytes)
    if not isinstance(public_key, rsa.RSAPublicKey):
        raise TypeError("Expected an RSA public key")
    return public_key


def encrypt_payload(payload: bytes, public_key: rsa.RSAPublicKey) -> EncryptedPayload:
    aes_key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    cipher = AESGCM(aes_key)
    ciphertext = cipher.encrypt(nonce=nonce, data=payload, associated_data=None)

    encrypted_key = public_key.encrypt(
        aes_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    return EncryptedPayload(encrypted_key=encrypted_key, nonce=nonce, ciphertext=ciphertext)


def decrypt_payload(payload: EncryptedPayload, private_key: rsa.RSAPrivateKey) -> bytes:
    aes_key = private_key.decrypt(
        payload.encrypted_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    cipher = AESGCM(aes_key)
    return cipher.decrypt(nonce=payload.nonce, data=payload.ciphertext, associated_data=None)
