"""Benchmark: cost of privacy.

Trains the same federated logistic-regression model under four settings and
reports final test accuracy, time per round, and the privacy budget spent:

    plain FedAvg | FedAvg + DP | FedAvg + HE | FedAvg + DP + HE

    python benchmarks/overhead_vs_accuracy.py --rounds 20 --key-bits 1024
    python benchmarks/overhead_vs_accuracy.py --backend ckks   # needs tenseal

Results are written to benchmarks/results.csv. Numbers depend on hardware;
run it on your own machine rather than quoting someone else's table.
"""
import argparse
import csv
import os
import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from securefed import Client, FederatedServer, GaussianMechanism, get_backend


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_logreg_train_fn(X, y, n_classes, epochs=1, lr=0.5):
    Y = np.eye(n_classes)[y]
    d = X.shape[1]

    def train(w):
        W = w.reshape(d + 1, n_classes)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        for _ in range(epochs):
            grad = Xb.T @ (softmax(Xb @ W) - Y) / len(X)
            W = W - lr * grad
        return W.ravel(), len(X)

    return train


def accuracy(w, X, y, n_classes):
    W = w.reshape(X.shape[1] + 1, n_classes)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return float(((Xb @ W).argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--backend", default="paillier", choices=["paillier", "ckks"])
    ap.add_argument("--key-bits", type=int, default=1024)
    args = ap.parse_args()

    n_classes, d = 3, 10
    X, y = make_classification(n_samples=4000, n_features=d, n_informative=6, n_classes=n_classes, random_state=1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=1)
    shards = np.array_split(np.arange(len(X_tr)), args.clients)
    w0 = np.zeros((d + 1) * n_classes)

    he_kwargs = {"key_bits": args.key_bits} if args.backend == "paillier" else {}
    settings = {
        "plain": dict(dp=False, he=False),
        "dp": dict(dp=True, he=False),
        "he": dict(dp=False, he=True),
        "dp+he": dict(dp=True, he=True),
    }
    rows = []
    for name, s in settings.items():
        clients = [Client(f"c{i}", make_logreg_train_fn(X_tr[idx], y_tr[idx], n_classes)) for i, idx in enumerate(shards)]
        dp = GaussianMechanism(args.clip, args.noise, seed=0) if s["dp"] else None
        he = get_backend(args.backend, **he_kwargs) if s["he"] else None
        server = FederatedServer(w0, clients, dp=dp, he_backend=he)
        t0 = time.perf_counter()
        hist = server.fit(args.rounds, verbose=False)
        elapsed = time.perf_counter() - t0
        row = {
            "setting": name,
            "accuracy": round(accuracy(server.weights, X_te, y_te, n_classes), 4),
            "sec_per_round": round(elapsed / args.rounds, 4),
            "he_sec_per_round": round(sum(h.encrypt_seconds for h in hist) / args.rounds, 4),
            "epsilon": round(hist[-1].epsilon, 2) if hist[-1].epsilon is not None else "",
        }
        rows.append(row)
        print(row)

    out = os.path.join(os.path.dirname(__file__), "results.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
