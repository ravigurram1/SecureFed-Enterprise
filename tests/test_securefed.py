import math

import numpy as np
import pytest

from securefed import (Client, FederatedServer, GaussianMechanism, ZCDPAccountant,
                       clip_by_l2_norm, noise_for_target_epsilon)


def test_clip_reduces_norm_and_keeps_direction():
    v = np.array([3.0, 4.0])
    c = clip_by_l2_norm(v, 1.0)
    assert math.isclose(np.linalg.norm(c), 1.0)
    assert np.allclose(c / np.linalg.norm(c), v / 5.0)
    assert np.array_equal(clip_by_l2_norm(np.array([0.1, 0.1]), 1.0), np.array([0.1, 0.1]))


def test_accountant_matches_formula_and_inverse():
    acc = ZCDPAccountant(delta=1e-5)
    acc.step(noise_multiplier=2.0, n=10)
    rho = 10 / (2 * 4.0)
    assert math.isclose(acc.epsilon, rho + 2 * math.sqrt(rho * math.log(1e5)))
    sigma = noise_for_target_epsilon(acc.epsilon, 1e-5, 10)
    assert math.isclose(sigma, 2.0, rel_tol=1e-9)


def test_gaussian_mechanism_noise_scale():
    mech = GaussianMechanism(max_norm=1.0, noise_multiplier=0.5, seed=0)
    noise = np.stack([mech.privatize(np.zeros(1000)) for _ in range(20)])
    assert abs(noise.std() - 0.5) < 0.02


def _linear_clients(n_clients, w_true, rng):
    clients = []
    for i in range(n_clients):
        X = rng.normal(size=(200, w_true.size))
        y = X @ w_true

        def train(w, X=X, y=y):
            for _ in range(5):
                w = w - 0.1 * X.T @ (X @ w - y) / len(X)
            return w, len(X)

        clients.append(Client(f"c{i}", train))
    return clients


def test_fedavg_converges():
    rng = np.random.default_rng(0)
    w_true = rng.normal(size=5)
    server = FederatedServer(np.zeros(5), _linear_clients(4, w_true, rng))
    server.fit(30, verbose=False)
    assert np.allclose(server.weights, w_true, atol=1e-3)


def test_paillier_aggregation_matches_plaintext():
    pytest.importorskip("phe")
    from securefed import PaillierBackend

    rng = np.random.default_rng(1)
    w_true = rng.normal(size=4)
    plain = FederatedServer(np.zeros(4), _linear_clients(3, w_true, np.random.default_rng(2)))
    enc = FederatedServer(np.zeros(4), _linear_clients(3, w_true, np.random.default_rng(2)),
                          he_backend=PaillierBackend(key_bits=512))
    plain.fit(3, verbose=False)
    enc.fit(3, verbose=False)
    assert np.allclose(plain.weights, enc.weights, atol=1e-6)


def test_torch_adapter_roundtrip():
    torch = pytest.importorskip("torch")
    from securefed.adapters.torch_adapter import get_flat_weights, set_flat_weights

    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))
    flat = get_flat_weights(model)
    set_flat_weights(model, flat * 0 + 0.25)
    assert np.allclose(get_flat_weights(model), 0.25)
    with pytest.raises(ValueError):
        set_flat_weights(model, np.zeros(flat.size + 1))
