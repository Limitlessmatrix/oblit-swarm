"""Ed25519 signing, verification, and canonical content addressing."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)


def canonical_json(value: Any) -> bytes:
    """Serialize value deterministically for hashing and Ed25519 signatures."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return prefixed SHA-256 content digest."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Stream-hash a file without loading it into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sha256_raw_hex(data: bytes) -> str:
    """Return unprefixed lowercase hex SHA-256 digest (matches HF LFS OIDs)."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class KeyPair:
    """Ed25519 signing keypair stored as raw 32-byte hex values."""

    private_hex: str
    public_hex: str

    @classmethod
    def generate(cls) -> "KeyPair":
        priv = Ed25519PrivateKey.generate()
        priv_raw = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        pub_raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return cls(private_hex=priv_raw.hex(), public_hex=pub_raw.hex())

    @classmethod
    def load_or_create(cls, path: Path) -> "KeyPair":
        """Load an Ed25519 key from a 0600 file, creating it if absent."""
        path = Path(path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(data["private_hex"]))
            pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
            return cls(private_hex=data["private_hex"], public_hex=pub_hex)
        kp = cls.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"private_hex": kp.private_hex, "public_hex": kp.public_hex}, indent=2)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(path, flags, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return kp

    def sign_bytes(self, payload: bytes) -> str:
        priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(self.private_hex))
        return priv.sign(payload).hex()

    def sign_object(self, domain: str, value: Any) -> str:
        """Sign a domain-separated canonical JSON document."""
        msg = domain.encode("utf-8") + b"\x00" + canonical_json(value)
        return self.sign_bytes(msg)


def verify_object(public_hex: str, sig_hex: str, domain: str, value: Any) -> bool:
    """Verify a domain-separated Ed25519 signature over canonical JSON."""
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex))
        sig = bytes.fromhex(sig_hex)
        msg = domain.encode("utf-8") + b"\x00" + canonical_json(value)
        pub.verify(sig, msg)
        return True
    except (ValueError, InvalidSignature):
        return False
