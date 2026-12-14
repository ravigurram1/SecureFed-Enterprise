"""Additively homomorphic encryption for secure aggregation.

The server only ever sees ciphertexts. It adds the encrypted client updates
together and returns the encrypted sum; only the key holder (a trusted key
authority, or the clients jointly) can decrypt the aggregate.

Backends
--------
* ``PaillierBackend`` (``pip install phe``): exact integer arithmetic on
  fixed-point encoded floats. Slow, but simple and dependency-light.
* ``CKKSBackend`` (``pip install tenseal``): packed approximate arithmetic on
  real vectors. Much faster for large models.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Sequence

import numpy as np


class HEBackend(ABC):
    name: str = "base"

    @abstractmethod
    def encrypt(self, vector: np.ndarray) -> Any: ...

    @abstractmethod
    def add(self, a: Any, b: Any) -> Any: ...

    @abstractmethod
    def decrypt(self, ciphertext: Any, length: int) -> np.ndarray: ...

    def sum(self, ciphertexts: Sequence[Any]) -> Any:
        if not ciphertexts:
            raise ValueError("nothing to aggregate")
        total = ciphertexts[0]
        for c in ciphertexts[1:]:
            total = self.add(total, c)
        return total


class PaillierBackend(HEBackend):
    name = "paillier"

    def __init__(self, key_bits: int = 2048, precision: float = 1e-8) -> None:
        try:
            from phe import paillier
        except ImportError as exc:  # pragma: no cover
            raise ImportError("PaillierBackend needs `pip install phe`") from exc
        self.public_key, self._private_key = paillier.generate_paillier_keypair(n_length=key_bits)
        self.precision = precision

    def encrypt(self, vector: np.ndarray) -> List[Any]:
        return [self.public_key.encrypt(float(x), precision=self.precision) for x in vector.ravel()]

    def add(self, a: List[Any], b: List[Any]) -> List[Any]:
        if len(a) != len(b):
            raise ValueError("ciphertext length mismatch")
        return [x + y for x, y in zip(a, b)]

    def decrypt(self, ciphertext: List[Any], length: int) -> np.ndarray:
        return np.array([self._private_key.decrypt(c) for c in ciphertext[:length]], dtype=np.float64)


class CKKSBackend(HEBackend):
    name = "ckks"

    def __init__(self, poly_modulus_degree: int = 8192, coeff_mod_bit_sizes=(60, 40, 40, 60),
                 global_scale: float = 2 ** 40) -> None:
        try:
            import tenseal as ts
        except ImportError as exc:  # pragma: no cover
            raise ImportError("CKKSBackend needs `pip install tenseal`") from exc
        self._ts = ts
        self.context = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree, -1, list(coeff_mod_bit_sizes))
        self.context.global_scale = global_scale
        self.context.generate_galois_keys()
        self.slots = poly_modulus_degree // 2

    def encrypt(self, vector: np.ndarray) -> List[Any]:
        flat = vector.ravel().tolist()
        return [self._ts.ckks_vector(self.context, flat[i:i + self.slots])
                for i in range(0, len(flat), self.slots)]

    def add(self, a: List[Any], b: List[Any]) -> List[Any]:
        if len(a) != len(b):
            raise ValueError("ciphertext length mismatch")
        return [x + y for x, y in zip(a, b)]

    def decrypt(self, ciphertext: List[Any], length: int) -> np.ndarray:
        out: list = []
        for chunk in ciphertext:
            out.extend(chunk.decrypt())
        return np.array(out[:length], dtype=np.float64)


def get_backend(name: str, **kwargs) -> HEBackend:
    name = name.lower()
    if name == "paillier":
        return PaillierBackend(**kwargs)
    if name == "ckks":
        return CKKSBackend(**kwargs)
    raise ValueError(f"unknown HE backend: {name}")
