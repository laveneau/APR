"""Les valeurs données au réseau pour chaque image, calculées une seule fois."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np
import unigpu as gpu

#: traits verticaux, horizontaux, et les deux diagonales
FILTERS = np.array([[[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
                    [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
                    [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],
                    [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]]], np.float32)


class Convolution(Protocol):
    """L'exercice 1, ou un autre calcul équivalent."""

    def __call__(self, images: gpu.DeviceArray, filters: gpu.DeviceArray,
                 result: gpu.DeviceArray, /) -> None:
        """Remplit ``result`` avec la convolution de chaque image par chaque filtre."""


class Pooling(Protocol):
    """L'exercice 2, ou un autre calcul équivalent."""

    def __call__(self, conv: gpu.DeviceArray, pool: int, result: gpu.DeviceArray,
                 /) -> None:
        """Remplit ``result`` avec le maximum de chaque carré de côté ``pool``."""


class Features(ABC):
    """Transforme des images (n, hauteur, largeur) en une matrice à n lignes."""

    @abstractmethod
    def __call__(self, images: np.ndarray) -> gpu.DeviceArray:
        """Une ligne de valeurs par image, sur le GPU."""


class PixelFeatures(Features):
    """Les pixels de l'image."""

    def __call__(self, images: np.ndarray) -> gpu.DeviceArray:
        """Copie les pixels sur le GPU, une ligne par image."""
        return gpu.to_device(images).reshape(len(images), images[0].size)


class ConvolutionFeatures(Features):
    """Des convolutions par des filtres fixes, puis un max-pooling."""

    def __init__(self, convolution: Convolution, max_pool: Pooling,
                 filters: np.ndarray = FILTERS, pool: int = 3) -> None:
        self._convolution, self._max_pool = convolution, max_pool
        self._filters, self._pool = filters, pool

    def __call__(self, images: np.ndarray) -> gpu.DeviceArray:
        """Calcule sur le GPU une ligne de valeurs par image."""
        n, height, width = images.shape
        shape = n, len(self._filters), height - 2, width - 2
        if shape[2] % self._pool or shape[3] % self._pool:
            raise ValueError(f"{self._pool} doit diviser {shape[2]} et {shape[3]}")
        conv = gpu.device_array(shape, np.float32)
        self._convolution(gpu.to_device(images), gpu.to_device(self._filters), conv)
        result = gpu.device_array(
            (*shape[:2], shape[2] // self._pool, shape[3] // self._pool), np.float32)
        self._max_pool(conv, self._pool, result)
        return result.reshape(n, result.size // n)
