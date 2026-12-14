"""TensorFlow / Keras adapter (same contract as the PyTorch adapter)."""
from __future__ import annotations

import numpy as np

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover
    raise ImportError("the TensorFlow adapter needs `pip install tensorflow`") from exc


def get_flat_weights(model: "tf.keras.Model") -> np.ndarray:
    return np.concatenate([w.ravel() for w in model.get_weights()]).astype(np.float64)


def set_flat_weights(model: "tf.keras.Model", flat: np.ndarray) -> None:
    shapes = [w.shape for w in model.get_weights()]
    new, offset = [], 0
    for s in shapes:
        n = int(np.prod(s))
        new.append(flat[offset:offset + n].reshape(s).astype(np.float32))
        offset += n
    if offset != flat.size:
        raise ValueError(f"vector has {flat.size} values, model needs {offset}")
    model.set_weights(new)


def make_tf_train_fn(model: "tf.keras.Model", x, y, epochs: int = 1, batch_size: int = 32):
    """``model`` must already be compiled with an optimizer and loss."""
    def train(global_weights: np.ndarray):
        set_flat_weights(model, global_weights)
        model.fit(x, y, epochs=epochs, batch_size=batch_size, verbose=0)
        return get_flat_weights(model), len(x)

    return train
