"""PyTorch adapter: flatten a model to a vector, load a vector back, and
build a ``LocalTrainFn`` for a client from a DataLoader."""
from __future__ import annotations

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("the PyTorch adapter needs `pip install torch`") from exc


def get_flat_weights(model: "nn.Module") -> np.ndarray:
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()]).double().numpy()


def set_flat_weights(model: "nn.Module", flat: np.ndarray) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(flat[offset:offset + n]).reshape(p.shape).to(p.dtype))
            offset += n
    if offset != flat.size:
        raise ValueError(f"vector has {flat.size} values, model needs {offset}")


def make_torch_train_fn(model: "nn.Module", loader, epochs: int = 1, lr: float = 0.05,
                        loss_fn=None, device: str = "cpu"):
    loss_fn = loss_fn or nn.CrossEntropyLoss()

    def train(global_weights: np.ndarray):
        set_flat_weights(model, global_weights)
        model.to(device).train()
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        seen = 0
        for _ in range(epochs):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss_fn(model(x), y).backward()
                opt.step()
                seen += len(y)
        return get_flat_weights(model), max(seen // epochs, 1)

    return train


def make_torch_eval_fn(model: "nn.Module", loader, device: str = "cpu"):
    def evaluate(flat: np.ndarray):
        set_flat_weights(model, flat)
        model.to(device).eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in loader:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += int((pred == y).sum())
                total += len(y)
        return {"accuracy": correct / max(total, 1)}

    return evaluate
