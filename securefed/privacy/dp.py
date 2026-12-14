"""Client-level differential privacy for federated updates.

Each client update is clipped to an L2 norm bound C and Gaussian noise
N(0, (sigma * C)^2) is added (the Gaussian mechanism). Privacy loss over
many rounds is tracked with zero-concentrated DP (zCDP):

    one round of the Gaussian mechanism with sensitivity C and noise sigma*C
    is rho = 1 / (2 * sigma^2) zCDP; rho adds up over rounds; and
    rho-zCDP implies (rho + 2*sqrt(rho * ln(1/delta)), delta)-DP.

Reference: Bun & Steinke, "Concentrated Differential Privacy" (TCC 2016).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def clip_by_l2_norm(update: np.ndarray, max_norm: float) -> np.ndarray:
    """Scale ``update`` so that its L2 norm is at most ``max_norm``."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = float(np.linalg.norm(update))
    if norm <= max_norm or norm == 0.0:
        return update.copy()
    return update * (max_norm / norm)


def gaussian_noise(shape, sigma: float, max_norm: float, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, sigma * max_norm, size=shape)


@dataclass
class ZCDPAccountant:
    """Tracks cumulative zCDP spend and converts it to (epsilon, delta)."""

    delta: float = 1e-5
    rho: float = field(default=0.0, init=False)
    steps: int = field(default=0, init=False)

    def step(self, noise_multiplier: float, n: int = 1) -> None:
        if noise_multiplier <= 0:
            raise ValueError("noise_multiplier must be positive")
        self.rho += n / (2.0 * noise_multiplier ** 2)
        self.steps += n

    @property
    def epsilon(self) -> float:
        if self.rho == 0:
            return 0.0
        return self.rho + 2.0 * math.sqrt(self.rho * math.log(1.0 / self.delta))


@dataclass
class GaussianMechanism:
    """Clip-then-noise privatiser for a flat update vector."""

    max_norm: float = 1.0
    noise_multiplier: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def privatize(self, update: np.ndarray) -> np.ndarray:
        clipped = clip_by_l2_norm(update, self.max_norm)
        return clipped + gaussian_noise(clipped.shape, self.noise_multiplier, self.max_norm, self._rng)


def noise_for_target_epsilon(epsilon: float, delta: float, rounds: int) -> float:
    """Smallest noise multiplier whose zCDP bound after ``rounds`` rounds is <= epsilon."""
    if epsilon <= 0 or rounds <= 0:
        raise ValueError("epsilon and rounds must be positive")
    log_term = math.log(1.0 / delta)
    # Solve rho + 2 sqrt(rho L) = eps for rho: sqrt(rho) = -sqrt(L) + sqrt(L + eps)
    sqrt_rho = -math.sqrt(log_term) + math.sqrt(log_term + epsilon)
    rho_total = sqrt_rho ** 2
    return math.sqrt(rounds / (2.0 * rho_total))
