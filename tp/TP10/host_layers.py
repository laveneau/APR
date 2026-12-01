"""Des couches calculées avec NumPy, pour vérifier l'exercice 4 sans GPU."""

from __future__ import annotations

import numpy as np

from layers import Layer
from numpy_layers import numpy_dense, numpy_dense_backward, numpy_relu, numpy_relu_backward


class HostDense(Layer):
    """La couche dense, avec ses poids dans un tableau NumPy."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights.copy()

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """La sortie de la couche ; l'entrée est gardée."""
        self._inputs = inputs
        return numpy_dense(inputs, self.weights)

    def backward(self, delta: np.ndarray) -> np.ndarray:
        """Le gradient selon l'entrée, avec les poids actuels."""
        return numpy_dense_backward(delta, self.weights)

    def update(self, delta: np.ndarray, rate: float) -> None:
        """Corrige les poids et les biais."""
        self.weights[:-1] -= rate * self._inputs.T @ delta
        self.weights[-1] -= rate * delta.sum(axis=0)


class HostRelu(Layer):
    """La couche ReLU."""

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """La sortie de la couche ; l'entrée est gardée."""
        self._inputs = inputs
        return numpy_relu(inputs)

    def backward(self, delta: np.ndarray) -> np.ndarray:
        """Le gradient selon l'entrée."""
        return numpy_relu_backward(self._inputs, delta)

    def update(self, delta: np.ndarray, rate: float) -> None:
        """Rien à faire : cette couche n'a pas de poids."""


class FirstLayer(Layer):
    """Une couche dont le gradient selon l'entrée est inutile.

    Son entrée contient les données, que l'apprentissage ne change pas.
    """

    def __init__(self, layer: Layer) -> None:
        self._layer = layer
        self.useless_gradient = False

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """La sortie de la couche."""
        outputs: np.ndarray = self._layer.forward(inputs)
        return outputs

    def backward(self, delta: np.ndarray) -> np.ndarray:
        """Le gradient selon l'entrée ; retient qu'il a été demandé."""
        self.useless_gradient = True
        gradient: np.ndarray = self._layer.backward(delta)
        return gradient

    def update(self, delta: np.ndarray, rate: float) -> None:
        """Corrige les poids de la couche."""
        self._layer.update(delta, rate)
