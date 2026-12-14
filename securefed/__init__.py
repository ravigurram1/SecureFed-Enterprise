"""SecureFed-Enterprise: privacy-preserving federated learning with
differential privacy and homomorphic encryption."""
from .core import Client, FederatedServer, RoundStats
from .crypto.he import CKKSBackend, HEBackend, PaillierBackend, get_backend
from .privacy.dp import (GaussianMechanism, ZCDPAccountant, clip_by_l2_norm,
                         noise_for_target_epsilon)

__version__ = "0.1.0"
__all__ = [
    "Client", "FederatedServer", "RoundStats",
    "HEBackend", "PaillierBackend", "CKKSBackend", "get_backend",
    "GaussianMechanism", "ZCDPAccountant", "clip_by_l2_norm", "noise_for_target_epsilon",
]
