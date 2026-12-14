"""Framework-agnostic federated learning loop.

Models are represented as flat float vectors. The framework adapters in
``securefed.adapters`` turn PyTorch / TensorFlow models into this form and
back, so the server, aggregation, DP and HE code never depends on a framework.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .crypto.he import HEBackend
from .privacy.dp import GaussianMechanism, ZCDPAccountant

# A local training function takes the current global weights and returns the
# client's new weights plus the number of local samples it trained on.
LocalTrainFn = Callable[[np.ndarray], "tuple[np.ndarray, int]"]


@dataclass
class Client:
    client_id: str
    train_fn: LocalTrainFn

    def local_update(self, global_weights: np.ndarray) -> "tuple[np.ndarray, int]":
        new_weights, n = self.train_fn(global_weights.copy())
        return new_weights - global_weights, n


@dataclass
class RoundStats:
    round: int
    clients: int
    seconds: float
    encrypt_seconds: float = 0.0
    epsilon: Optional[float] = None
    metrics: Dict[str, float] = field(default_factory=dict)


class FederatedServer:
    """Runs FedAvg with optional client-level DP and homomorphic aggregation.

    With ``he_backend`` set, every client encrypts its (already privatised)
    weighted update; the server adds ciphertexts and decrypts only the sum.
    With ``dp`` set, each client clips and noises its update before sending.
    """

    def __init__(self, initial_weights: np.ndarray, clients: Sequence[Client],
                 dp: Optional[GaussianMechanism] = None,
                 he_backend: Optional[HEBackend] = None,
                 delta: float = 1e-5,
                 server_lr: float = 1.0) -> None:
        if not clients:
            raise ValueError("need at least one client")
        self.weights = np.asarray(initial_weights, dtype=np.float64).copy()
        self.clients = list(clients)
        self.dp = dp
        self.he = he_backend
        self.server_lr = server_lr
        self.accountant = ZCDPAccountant(delta=delta) if dp else None
        self.history: List[RoundStats] = []

    def run_round(self, round_idx: int, eval_fn: Optional[Callable[[np.ndarray], Dict[str, float]]] = None) -> RoundStats:
        t0 = time.perf_counter()
        updates, counts = [], []
        for client in self.clients:
            delta_w, n = client.local_update(self.weights)
            if self.dp is not None:
                delta_w = self.dp.privatize(delta_w)
            updates.append(delta_w)
            counts.append(n)

        total = float(sum(counts))
        weights = [n / total for n in counts]
        enc_time = 0.0
        if self.he is not None:
            te = time.perf_counter()
            cts = [self.he.encrypt(w * u) for w, u in zip(weights, updates)]
            agg_ct = self.he.sum(cts)
            aggregate = self.he.decrypt(agg_ct, self.weights.size)
            enc_time = time.perf_counter() - te
        else:
            aggregate = np.sum([w * u for w, u in zip(weights, updates)], axis=0)

        self.weights = self.weights + self.server_lr * aggregate
        if self.accountant is not None:
            self.accountant.step(self.dp.noise_multiplier)

        stats = RoundStats(
            round=round_idx,
            clients=len(self.clients),
            seconds=time.perf_counter() - t0,
            encrypt_seconds=enc_time,
            epsilon=self.accountant.epsilon if self.accountant else None,
            metrics=eval_fn(self.weights) if eval_fn else {},
        )
        self.history.append(stats)
        return stats

    def fit(self, rounds: int, eval_fn=None, verbose: bool = True) -> List[RoundStats]:
        for r in range(1, rounds + 1):
            s = self.run_round(r, eval_fn)
            if verbose:
                eps = f" eps={s.epsilon:.2f}" if s.epsilon is not None else ""
                met = " ".join(f"{k}={v:.4f}" for k, v in s.metrics.items())
                print(f"round {r:3d} | {s.seconds:6.2f}s (HE {s.encrypt_seconds:5.2f}s){eps} {met}")
        return self.history
