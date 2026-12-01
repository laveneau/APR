"""Lecture et écriture d'images, sous forme de tableaux NumPy ``(hauteur, largeur, 3)``.

Le format PPM binaire (P6) est lu et écrit sans dépendance. Les autres formats
(JPEG, PNG...) passent par Pillow, s'il est installé (``pip install pillow``).

Pour un GPU, :func:`pack` range chaque pixel dans un entier de 32 bits (rouge +
256 vert + 65536 bleu) : l'image est alors un tableau à une dimension.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["pack", "read_image", "unpack", "write_image"]


def read_image(path: str | Path) -> np.ndarray:
    """Lit une image RGB 8 bits ; retourne un tableau contigu ``uint8`` (h, l, 3)."""
    path = Path(path)
    if path.suffix.lower() in (".ppm", ".pnm"):
        return _read_ppm(path)
    return np.ascontiguousarray(np.asarray(_pillow().open(path).convert("RGB")))


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Écrit une image RGB 8 bits (le format dépend de l'extension)."""
    path = Path(path)
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if path.suffix.lower() in (".ppm", ".pnm"):
        height, width = image.shape[:2]
        with path.open("wb") as file:
            file.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
            file.write(image.tobytes())
    else:
        _pillow().fromarray(image).save(path)


def pack(image: np.ndarray) -> np.ndarray:
    """Les pixels d'une image, rangés chacun dans un entier."""
    rgb = image.reshape(-1, 3).astype(np.int32)
    packed: np.ndarray = rgb[:, 0] + (rgb[:, 1] << 8) + (rgb[:, 2] << 16)
    return packed


def unpack(pixels: np.ndarray, height: int, width: int) -> np.ndarray:
    """L'image dont ce sont les pixels."""
    channels = [(pixels >> shift) & 255 for shift in (0, 8, 16)]
    return np.stack(channels, axis=-1).astype(np.uint8).reshape(height, width, 3)


def _read_ppm(path: Path) -> np.ndarray:
    """Lit une image PPM binaire (P6), avec d'éventuels commentaires."""
    data = path.read_bytes()
    fields: list[bytes] = []
    position = 0
    while len(fields) < 4:  # P6, largeur, hauteur, valeur maximale
        while data[position:position + 1].isspace():
            position += 1
        if data[position:position + 1] == b"#":  # commentaire jusqu'à la fin de ligne
            position = data.index(b"\n", position) + 1
            continue
        start = position
        while not data[position:position + 1].isspace():
            position += 1
        fields.append(data[start:position])
    magic, width, height, maximum = fields[0], int(fields[1]), int(fields[2]), int(fields[3])
    if magic != b"P6" or maximum != 255:
        raise ValueError(f"{path} : seul le PPM binaire 8 bits (P6, 255) est lu")
    pixels = np.frombuffer(data, np.uint8, width * height * 3, position + 1)
    return pixels.reshape(height, width, 3).copy()


def _pillow() -> Any:
    """Charge Pillow, demandé seulement pour les autres formats que PPM."""
    try:
        from PIL import Image
    except ImportError as error:  # pragma: no cover - dépend de l'installation
        raise ImportError("ce format d'image demande Pillow : pip install pillow") from error
    return Image
