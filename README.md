# SecureFed-Enterprise

Privacy-preserving collaborative AI: train one machine-learning model across several organisations without any of them sharing raw data.

SecureFed-Enterprise combines three layers of protection:

| Layer | What it protects against | How |
|---|---|---|
| **Federated learning** (FedAvg) | Raw data leaving an organisation | Only model updates are exchanged |
| **Differential privacy** (client-level, Gaussian mechanism) | Updates leaking individual records | Each update is clipped to an L2 bound and noised; budget tracked with zCDP |
| **Homomorphic encryption** (Paillier or CKKS) | The server seeing any single client's update | Clients encrypt updates; the server adds ciphertexts and only the aggregate is decrypted |

The core is framework-agnostic (models are flat vectors); adapters are provided for **PyTorch** and **TensorFlow/Keras**.

## Install

```bash
pip install -e .                 # core (numpy only)
pip install -e ".[paillier]"     # + Paillier HE (phe)
pip install -e ".[ckks]"         # + CKKS HE (tenseal), faster for large models
pip install -e ".[torch]"        # + PyTorch adapter
pip install -e ".[dev]"          # everything needed for tests and examples
```

## Quick start

```python
from securefed import Client, FederatedServer, GaussianMechanism, PaillierBackend
from securefed.adapters.torch_adapter import get_flat_weights, make_torch_train_fn, make_torch_eval_fn

clients = [Client(f"org-{i}", make_torch_train_fn(build_model(), loader_i)) for i, loader_i in enumerate(loaders)]

server = FederatedServer(
    initial_weights=get_flat_weights(build_model()),
    clients=clients,
    dp=GaussianMechanism(max_norm=1.0, noise_multiplier=0.8),   # client-level DP
    he_backend=PaillierBackend(key_bits=2048),                 # encrypted aggregation
)
server.fit(rounds=20, eval_fn=make_torch_eval_fn(build_model(), test_loader))
print("privacy spent: epsilon =", server.accountant.epsilon)
```

To choose the noise for a target budget:

```python
from securefed import noise_for_target_epsilon
sigma = noise_for_target_epsilon(epsilon=8.0, delta=1e-5, rounds=50)
```

## Examples and benchmark

```bash
python examples/torch_synthetic.py           # 5 simulated organisations, DP
python examples/torch_synthetic.py --he      # DP + Paillier aggregation

python benchmarks/overhead_vs_accuracy.py --rounds 20 --key-bits 2048
python benchmarks/overhead_vs_accuracy.py --backend ckks
```

The benchmark trains the same model under *plain*, *DP*, *HE* and *DP+HE* and writes test accuracy, seconds per round, encryption time and epsilon to `benchmarks/results.csv`. Expected pattern: HE gives the **same accuracy** as plaintext (the arithmetic is exact or near-exact) but costs time; DP costs accuracy in proportion to the noise. Run it on your own hardware; timings vary.

## Layout

```
securefed/
  core.py              FederatedServer, Client, round loop
  privacy/dp.py        clipping, Gaussian mechanism, zCDP accountant
  crypto/he.py         Paillier and CKKS backends behind one interface
  adapters/            PyTorch and TensorFlow adapters
benchmarks/            encryption overhead vs. accuracy
examples/              runnable end-to-end example
tests/                 pytest suite
```

## Security notes

* The privacy guarantee is **client-level** (protects each organisation's whole contribution per round). The epsilon reported assumes every client participates every round; it does not use subsampling amplification, so it is conservative.
* In this reference implementation one key pair decrypts the aggregate. In production, hold the private key in a separate key authority or use threshold decryption so the aggregation server never holds it.
* Paillier encrypts each parameter separately, which is slow for large models; use CKKS (packed) for those.

## Related publications

This library packages ideas from the author's work on secure federated learning (Paper #1) and federated learning with homomorphic encryption (Paper #9). It is an independent implementation of the techniques described above, not a line-by-line reproduction of the papers' experiments. Paper citations will be added here.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

## License

MIT
