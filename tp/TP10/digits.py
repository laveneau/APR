"""Les images des chiffres : calculées, ou lues dans les fichiers de MNIST.

Une image contient 26 x 26 réels entre 0 (noir) et 1 (blanc). Ce sont celles de MNIST
(28 x 28), sans leur bord.
"""

from __future__ import annotations

import io
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

SIDE = 26
NB_CLASSES = 10

#: les images (n, 26, 26), puis les chiffres (n,)
Digits = tuple[np.ndarray, np.ndarray]


class DigitSource(ABC):
    """Donne des images de chiffres."""

    @abstractmethod
    def training(self) -> Digits:
        """Les images pour apprendre."""

    @abstractmethod
    def test(self) -> Digits:
        """D'autres images, pour vérifier."""


# ---- des chiffres calculés ------------------------------------------------------

#: les 7 segments d'un afficheur : leur début et leur fin (ligne, colonne), où 1 est
#: la moitié de la hauteur, et la largeur
BARS = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1],
                 [1, 0, 2, 0], [1, 1, 2, 1], [2, 0, 2, 1]], np.float32)

#: les segments allumés pour chaque chiffre
LIT = np.array([[int(lit) for lit in text] for text in (
    "1110111", "0010010", "1011101", "1011011", "0111010",
    "1101011", "1101111", "1010010", "1111111", "1111011")], bool)


class SegmentDigits(DigitSource):
    """Des chiffres d'afficheur, dont la forme et la place changent à chaque image.

    :param noise: l'écart type du bruit ajouté à chaque pixel.
    """

    def __init__(self, nb_training: int, nb_test: int, noise: float = 0.1) -> None:
        self._sizes = nb_training, nb_test
        self._noise = noise

    def training(self) -> Digits:
        """Les images pour l'apprentissage, toujours les mêmes."""
        return self._draw(self._sizes[0], np.random.default_rng(1))

    def test(self) -> Digits:
        """Des images différentes, toujours les mêmes."""
        return self._draw(self._sizes[1], np.random.default_rng(2))

    def _draw(self, n: int, rng: np.random.Generator) -> Digits:
        """Dessine ``n`` chiffres, de tailles et de positions variées."""
        labels = rng.integers(0, NB_CLASSES, n, dtype=np.int32)

        def choose(low: float, high: float) -> np.ndarray:
            return rng.uniform(low, high, (n, 1, 1, 1)).astype(np.float32)

        half, width, thickness = choose(6.5, 9), choose(7, 11), choose(1, 1.8)
        slant, top, left = choose(0, 0.25), choose(3, 5), choose(6, 8)
        y = np.arange(SIDE, dtype=np.float32)[:, None] - top
        x = np.arange(SIDE, dtype=np.float32) - left + slant * (y - half)
        start_y, start_x, end_y, end_x = BARS.T[:, None, :, None, None]
        inside = ((y >= start_y * half - thickness) & (y <= end_y * half + thickness)
                  & (x >= start_x * width - thickness) & (x <= end_x * width + thickness))
        shapes = (inside & LIT[labels][:, :, None, None]).any(axis=1)
        images = shapes * choose(0.6, 1)[:, 0] + rng.normal(0, self._noise, shapes.shape)
        return np.clip(images, 0, 1).astype(np.float32), labels


# ---- les chiffres de MNIST ------------------------------------------------------

class MnistFiles(DigitSource):
    """Les fichiers CSV de MNIST, qui peuvent être dans un fichier zip.

    Une ligne contient un chiffre, puis les 784 pixels de son image.
    """

    def __init__(self, folder: str | Path) -> None:
        self._folder = Path(folder)

    def training(self) -> Digits:
        """Les images pour l'apprentissage."""
        return self._load("mnist_train_small.csv")

    def test(self) -> Digits:
        """Les images de test."""
        return self._load("mnist_test.csv")

    def _load(self, name: str) -> Digits:
        """Lit un fichier, et retire le bord de chaque image."""
        table = np.loadtxt(io.StringIO(self._text(name)), delimiter=",", dtype=np.uint8, ndmin=2)
        images = table[:, 1:].reshape(-1, 28, 28)[:, 1:27, 1:27] / np.float32(255)
        return np.ascontiguousarray(images), table[:, 0].astype(np.int32)

    def _text(self, name: str) -> str:
        """Le contenu du fichier, qui peut être compressé."""
        path, zipped = self._folder / name, self._folder / f"{name}.zip"
        if path.exists():
            return path.read_text()
        if zipped.exists():
            with zipfile.ZipFile(zipped) as archive:
                return archive.read(name).decode()
        raise FileNotFoundError(f"ni {path} ni {zipped} n'existent")


def shifted(images: np.ndarray, distance: int, rng: np.random.Generator) -> np.ndarray:
    """Déplace chaque image au hasard, d'au plus ``distance`` pixels dans chaque sens.

    Les pixels qui entrent dans l'image sont noirs.
    """
    n, height, width = images.shape
    padded = np.pad(images, ((0, 0), (distance, distance), (distance, distance)))
    top, left = rng.integers(0, 2 * distance + 1, (2, n, 1, 1))
    return padded[np.arange(n)[:, None, None], top + np.arange(height)[:, None],
                  left + np.arange(width)]
