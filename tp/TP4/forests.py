"""Des arbres et des forêts, et leurs racines (exercice 1)."""

from __future__ import annotations

from random import Random


def random_chain(rng: Random, size: int) -> list[int]:
    """Un seul arbre, sans branche : chaque nœud a un seul fils, sauf le dernier."""
    order = rng.sample(range(size), size)
    parent = [order[0]] * size
    for father, node in zip(order, order[1:], strict=False):
        parent[node] = father
    return parent


def random_forest(rng: Random, size: int, roots: int = 3) -> list[int]:
    """Une forêt, où le père d'un nœud est souvent le nœud précédent."""
    order = rng.sample(range(size), size)
    parent = list(range(size))
    for rank in range(roots, size):
        previous = rng.random() < 0.7
        parent[order[rank]] = order[rank - 1 if previous else rng.randrange(rank)]
    return parent


def roots_of(parent: list[int]) -> list[int]:
    """La racine de chaque nœud."""
    roots = []
    for node in range(len(parent)):
        while parent[node] != node:
            node = parent[node]
        roots.append(node)
    return roots
