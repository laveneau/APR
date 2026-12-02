"""Conversion sépia d'une image : transferts entre l'hôte et le GPU (cours 4, section 3.1).

Deux implantations de la même interface (:class:`ImageFilter`) : une avec
NumPy, sur le CPU, et une sur le GPU, qui mesure séparément le temps des
transferts et celui du noyau.

    python -m exemples.cours4.sepia   # image de synthèse de 12 Mpixels
    python -m exemples.cours4.sepia --image photo.jpg --output sortie.jpg
"""

from __future__ import annotations

import argparse
import time
from abc import ABC, abstractmethod

import numpy as np
import unigpu as gpu

from opp.gpu import GpuChrono, nb_blocks

#: coefficients de la conversion : une ligne par composante (R, G, B)
SEPIA = np.array(
    [
        [0.393, 0.769, 0.189],
        [0.349, 0.686, 0.168],
        [0.272, 0.534, 0.131],
    ],
    np.float32,
)


class ImageFilter(ABC):
    """Un filtre d'image : tableau (hauteur, largeur, 3) d'octets -> même
    format."""

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """L'image filtrée (une nouvelle image)."""


class NumpySepia(ImageFilter):
    """Le filtre sur le CPU, avec NumPy."""

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Un produit de matrices pour toute l'image."""
        return np.minimum(image @ SEPIA.T, 255).astype(np.uint8)


@gpu.jit
def rgb_to_sepia(source, destination, nb_pixels):
    """Un thread par pixel."""
    i = gpu.grid(1)
    # garde-fou : nb_pixels n'est pas un multiple de la taille des blocs
    if i < nb_pixels:
        r = source[i, 0]
        g = source[i, 1]
        b = source[i, 2]
        destination[i, 0] = gpu.uint8(
            min(255.0, 0.393 * r + 0.769 * g + 0.189 * b)
        )
        destination[i, 1] = gpu.uint8(
            min(255.0, 0.349 * r + 0.686 * g + 0.168 * b)
        )
        destination[i, 2] = gpu.uint8(
            min(255.0, 0.272 * r + 0.534 * g + 0.131 * b)
        )


class GpuSepia(ImageFilter):
    """Le filtre sur GPU ; :attr:`timings` donne la durée de chaque étape
    (ms)."""

    def __init__(self, threads: int = 256) -> None:
        self.threads = threads
        self.timings: dict[str, float] = {}

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Copie l'image sur le GPU, la convertit et la recopie."""
        height, width, _ = image.shape
        nb_pixels = height * width
        # une ligne par pixel
        pixels = np.ascontiguousarray(image).reshape(nb_pixels, 3)
        result = np.empty_like(pixels)
        with GpuChrono() as down:
            # hôte -> GPU
            d_source = gpu.to_device(pixels)
            d_destination = gpu.device_array_like(d_source)
        with GpuChrono() as kernel:
            rgb_to_sepia[
                nb_blocks(nb_pixels, self.threads), self.threads
            ](d_source, d_destination, nb_pixels)
        with GpuChrono() as up:
            # GPU -> hôte
            d_destination.copy_to_host(result)
        self.timings = {
            "vers le GPU": down.elapsed_milliseconds(),
            "noyau": kernel.elapsed_milliseconds(),
            "vers l'hôte": up.elapsed_milliseconds(),
        }
        return result.reshape(height, width, 3)


def synthetic_image(height: int = 3000, width: int = 4000) -> np.ndarray:
    """Un dégradé de couleurs, pour ne pas dépendre d'un fichier."""
    y, x = np.mgrid[0:height, 0:width]
    return np.stack(
        [x * 255 // width, y * 255 // height, (x + y) % 256], axis=-1
    ).astype(np.uint8)


def main() -> None:
    """Compare les deux filtres sur l'image choisie."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--image", help="image à convertir (sinon : image de synthèse)"
    )
    parser.add_argument("--output", help="fichier résultat")
    parser.add_argument(
        "--device", default=None, help="sim, metal, cuda, opencl..."
    )
    options = parser.parse_args()
    if options.device:
        gpu.select_device(options.device)
    if options.image:
        from PIL import Image

        image = np.asarray(Image.open(options.image).convert("RGB"))
    else:
        image = synthetic_image()

    gpu_filter = GpuSepia()
    gpu_filter.apply(image[:16, :16])  # compilation du noyau
    for name, image_filter in [
        ("NumPy", NumpySepia()),
        ("GPU", gpu_filter),
    ]:
        start = time.perf_counter()
        result = image_filter.apply(image)
        print(
            f"{name:>6} : {(time.perf_counter() - start) * 1e3:7.1f} ms"
        )
    for step, duration in gpu_filter.timings.items():
        print(f"         dont {step:<12} {duration:6.2f} ms")
    if options.output:
        from PIL import Image

        Image.fromarray(result).save(options.output)


if __name__ == "__main__":
    main()
