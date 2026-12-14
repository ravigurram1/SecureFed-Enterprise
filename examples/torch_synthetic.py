"""Federated training of a small PyTorch MLP across 5 simulated organisations,
with client-level DP and (optionally) Paillier-encrypted aggregation.

    python examples/torch_synthetic.py            # DP only
    python examples/torch_synthetic.py --he       # DP + homomorphic aggregation
"""
import argparse

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from securefed import Client, FederatedServer, GaussianMechanism, PaillierBackend
from securefed.adapters.torch_adapter import (get_flat_weights, make_torch_eval_fn,
                                              make_torch_train_fn)


def build_model(n_features: int, n_classes: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_features, 16), nn.ReLU(), nn.Linear(16, n_classes))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--noise", type=float, default=0.5, help="DP noise multiplier (0 = no DP)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--he", action="store_true", help="use Paillier secure aggregation")
    args = ap.parse_args()
    torch.manual_seed(0)

    X, y = make_classification(n_samples=3000, n_features=20, n_informative=10, n_classes=3, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
    to_ds = lambda a, b: TensorDataset(torch.tensor(a, dtype=torch.float32), torch.tensor(b))

    shards = np.array_split(np.random.default_rng(0).permutation(len(X_tr)), args.clients)
    clients = []
    for i, idx in enumerate(shards):
        loader = DataLoader(to_ds(X_tr[idx], y_tr[idx]), batch_size=32, shuffle=True)
        clients.append(Client(f"org-{i}", make_torch_train_fn(build_model(20, 3), loader, epochs=1, lr=0.1)))

    eval_model = build_model(20, 3)
    eval_fn = make_torch_eval_fn(eval_model, DataLoader(to_ds(X_te, y_te), batch_size=256))
    dp = GaussianMechanism(max_norm=args.clip, noise_multiplier=args.noise, seed=0) if args.noise > 0 else None
    he = PaillierBackend(key_bits=1024) if args.he else None

    server = FederatedServer(get_flat_weights(eval_model), clients, dp=dp, he_backend=he)
    server.fit(args.rounds, eval_fn=eval_fn)


if __name__ == "__main__":
    main()
