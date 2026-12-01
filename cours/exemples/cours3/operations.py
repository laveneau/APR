"""Appliquer les patrons du chapitre 3 avec vos propres fonctions.

Un terminal n'accepte que les opérations usuelles (+, max...) ; en Python, un patron
accepte n'importe quelle fonction :

    python exemples/cours3/operations.py
"""

from __future__ import annotations

from pathlib import Path

from unipram import Algorithm

#: une fonction affine x -> a x + b, représentée par (a, b)
Affine = tuple[int, int]


def square(x: int) -> int:
    """La fonction appliquée par MAP."""
    return x * x


def carry(low: int | None, high: int | None) -> int | None:
    """La retenue qui sort de deux tranches : 1, 0, ou None (propage)."""
    return low if high is None else high


def compose(first: Affine, second: Affine) -> Affine:
    """La fonction affine qui applique first, puis second."""
    (a1, b1), (a2, b2) = first, second
    return a2 * a1, a2 * b1 + b2


def read(name: str) -> Algorithm:
    """Lit un algorithme dans un fichier ``.pram`` de ce dossier."""
    return Algorithm.read(Path(__file__).parent / f"{name}.pram")


def main() -> None:
    """Utilise MAP, puis SCAN avec deux opérations associatives."""
    scan = read("scan")

    squares = read("map").run([1, 2, 3, 4, 5, 6, 7, 8], square)
    print("carrés :", squares.result)

    functions = scan.run([(2, 1)] * 4, compose)
    print("suite :", [b for a, b in functions.arrays["Y"]])

    total = read("addition").run([0, 1, 1], [1, 1, 0], carry, scan)
    print("6 + 3 :", total.result)


if __name__ == "__main__":
    main()
