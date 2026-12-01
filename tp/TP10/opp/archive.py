"""Prépare l'archive de votre TP, à envoyer sur Google Colab.

    python -m opp.archive        # crée colab.zip dans le dossier du TP

L'archive contient les fichiers du dossier courant, sauf ce qui est inutile sur
Colab : environnements virtuels, fichiers cachés, caches, sujets et archives.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path

ARCHIVE = "colab.zip"
IGNORED_FOLDERS = {"__pycache__"}
IGNORED_SUFFIXES = {".ipynb", ".pdf", ".zip"}


def useful_files(folder: Path) -> Iterator[Path]:
    """Les fichiers de ``folder`` à envoyer, sous-dossiers compris."""
    for path in sorted(folder.iterdir()):
        if path.name.startswith(".") or path.is_symlink():
            continue
        if path.is_dir():
            # pyvenv.cfg : un environnement virtuel, quel que soit son nom
            if path.name not in IGNORED_FOLDERS and not (path / "pyvenv.cfg").exists():
                yield from useful_files(path)
        elif path.suffix not in IGNORED_SUFFIXES:
            yield path


def create_archive(folder: Path) -> Path:
    """Crée l'archive de ``folder``, et retourne son chemin."""
    archive = folder / ARCHIVE
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in useful_files(folder):
            zipped.write(path, path.relative_to(folder))
    return archive


def main() -> None:
    """Crée l'archive du TP qui est dans le dossier courant."""
    folder = Path.cwd()
    if not (folder / "student").is_dir():
        raise SystemExit("lancez cette commande dans le dossier du TP")
    print(f"archive à envoyer sur Colab : {create_archive(folder)}")


if __name__ == "__main__":
    main()
