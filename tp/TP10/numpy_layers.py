"""Les calculs des couches, faits avec NumPy pour vérifier les vôtres."""

from __future__ import annotations

import numpy as np


def numpy_conv_relu(images: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """La convolution de chaque image par chaque filtre 3 x 3, puis ReLU."""
    windows = np.lib.stride_tricks.sliding_window_view(images, (3, 3), axis=(1, 2))
    conv: np.ndarray = np.einsum("nyxij,fij->nfyx", windows, filters, optimize=True)
    return np.maximum(conv, np.float32(0))


def numpy_max_pool(conv: np.ndarray, pool: int) -> np.ndarray:
    """Le maximum de chaque carré de ``pool`` x ``pool`` valeurs."""
    n, count, height, width = conv.shape
    squares = conv.reshape(n, count, height // pool, pool, width // pool, pool)
    result: np.ndarray = squares.max(axis=(3, 5))
    return result


def numpy_dense(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """La dernière ligne de ``weights`` contient les biais."""
    outputs: np.ndarray = inputs @ weights[:-1] + weights[-1]
    return outputs


def numpy_dense_backward(delta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Le gradient d'une couche dense selon son entrée."""
    result: np.ndarray = delta @ weights[:-1].T
    return result


def numpy_relu(inputs: np.ndarray) -> np.ndarray:
    """Les valeurs négatives deviennent 0."""
    return np.maximum(inputs, 0)


def numpy_relu_backward(inputs: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Garde ``delta`` là où l'entrée est positive, et met 0 ailleurs."""
    return np.where(inputs > 0, delta, 0)


def numpy_softmax_gradient(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Le gradient de l'erreur selon les scores."""
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    gradient: np.ndarray = powers / powers.sum(axis=1, keepdims=True)
    gradient[np.arange(len(labels)), labels] -= 1
    return gradient / len(labels)
