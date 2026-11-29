"""D'autres algorithmes PRAM classiques (cours 2, section 4 « Pour aller plus loin »).

Chaque algorithme est donné avec son modèle et son coût (temps, travail) ; le
simulateur vérifie les deux. Tous tournent aussi sur threads et sur GPU, sauf
:func:`rank_sort_crcw` (mode fusion, simulateur seulement).

=========================  =========  ================  =============================
algorithme                 modèle     temps             travail
=========================  =========  ================  =============================
diffusion                  EREW       O(log n)          O(n)
OU logique                 CRCW (c)   O(1)              O(n)
premier 1 d'un tableau     CRCW (c)   O(1)              O(n²)
somme en arbre             EREW       O(log n)          O(n)
somme de Brent             EREW       O(log n)          O(n), avec n/log n PE
produit matrice-vecteur    CREW       O(log n)          O(n²)
fusion par co-rang         CREW       O(log n)          O(n log n)
tri par rang               CREW       O(log n)          O(n²)
tri par rang               CRCW (f)   O(1)              O(n²)
=========================  =========  ================  =============================

(c) mode consistant, (f) mode fusion.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from unipram import NIL, PRAM, PramArray

__all__ = [
    "brent_sum",
    "broadcast",
    "first_one",
    "logical_or",
    "matrix_vector",
    "merge",
    "rank_sort",
    "rank_sort_crcw",
    "tree_sum",
]


# ---- diffusion EREW : chaque pas double le nombre de copies ------------------------


def copy_doubling(i, filled, copies):
    if i + filled < copies.size:
        copies[i + filled] = copies[i]


def broadcast(machine: PRAM, value: int, n: int) -> list[int]:
    """Copie ``value`` dans ``n`` cases sans lecture concurrente :
    ``log n`` pas.

    En CREW, un seul pas suffit (tous les PE lisent la même case) ; en
    EREW, les ``k`` cases déjà remplies sont lues par ``k`` PE
    différents.

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> broadcast(machine, 7, 5)
    [7, 7, 7, 7, 7]
    >>> machine.costs()
    '3 pas, travail 7, 4 PE au plus'
    """
    copies = machine.array([value] + [0] * (n - 1), name="copies")
    filled = 1
    while filled < n:
        machine.parallel_for(filled, copy_doubling, filled, copies)
        filled *= 2
    return machine.read(copies).tolist()


# ---- OU logique et premier 1 : CRCW consistant, O(1) -----------------------------


def write_one_if_set(i, bits, result):
    if bits[i] != 0:
        result[0] = 1  # toutes les écritures concurrentes valent 1


def logical_or(machine: PRAM, bits: Sequence[int]) -> int:
    """OU de ``n`` booléens en un pas (CRCW, mode consistant).

    >>> from unipram import ConsistentWrite, Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.CRCW, ConsistentWrite())
    >>> logical_or(machine, [0, 1, 0, 1])
    1
    """
    data = machine.array(bits, np.int32, name="bits")
    result = machine.zeros(1, name="result")
    machine.parallel_for(data.size, write_one_if_set, data, result)
    return int(machine.read(result)[0])


def mark_not_first(pe, bits, not_first):
    i = pe // bits.size
    j = pe % bits.size
    if j < i:
        if bits[j] != 0 and bits[i] != 0:
            not_first[i] = 1  # un 1 précède le 1 de la case i


def write_first(i, bits, not_first, result):
    if bits[i] != 0 and not_first[i] == 0:
        result[0] = i  # un seul PE écrit : celui du premier 1


def first_one(machine: PRAM, bits: Sequence[int]) -> int:
    """Indice du premier 1 (``NIL`` s'il n'y en a pas), en deux pas avec
    ``n²`` PE.

    >>> from unipram import ConsistentWrite, Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.CRCW, ConsistentWrite())
    >>> first_one(machine, [0, 0, 1, 0, 1])
    2
    """
    data = machine.array(bits, np.int32, name="bits")
    not_first = machine.zeros(data.size, name="notFirst")
    result = machine.full(1, NIL, name="result")
    machine.parallel_for(
        data.size * data.size, mark_not_first, data, not_first
    )
    machine.parallel_for(data.size, write_first, data, not_first, result)
    return int(machine.read(result)[0])


# ---- somme en arbre (EREW) et théorème de Brent -------------------------------------


def add_pairs(pe, stride, values):
    i = 2 * stride * pe
    if i + stride < values.size:
        values[i] = values[i] + values[i + stride]


def _tree_sum(machine: PRAM, values: PramArray) -> None:
    stride = 1
    while stride < values.size:
        nb_pe = (values.size + 2 * stride - 1) // (2 * stride)
        machine.parallel_for(nb_pe, add_pairs, stride, values)
        stride *= 2


def tree_sum(machine: PRAM, values: Sequence[int]) -> int:
    """Somme en arbre : au pas ``k``, ``n/2^k`` PE additionnent deux
    cases distantes de ``2^(k-1)``.

    Travail ``n/2 + n/4 + ... = n - 1`` additions : autant qu'en
    séquentiel.

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> tree_sum(machine, range(1, 9))
    36
    >>> machine.costs()
    '3 pas, travail 7, 4 PE au plus'
    """
    data = machine.array(values, name="values")
    _tree_sum(machine, data)
    return int(machine.read(data)[0])


def accumulate_block(pe, k, block, values, partial):
    i = pe * block + k
    if i < values.size:
        partial[pe] = partial[pe] + values[i]


def brent_sum(machine: PRAM, values: Sequence[int]) -> int:
    """Somme avec ``p = n / log n`` PE seulement (théorème de Brent).

    Chaque PE additionne d'abord en séquentiel un bloc de ``log n``
    valeurs (``log n`` pas), puis on fait la somme en arbre des ``p``
    sommes partielles (``log p`` pas). Le temps reste en ``O(log n)``,
    mais il n'y a plus que ``n / log n`` PE : le coût ``p x temps``
    devient ``O(n)``, optimal.

    >>> from unipram import Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.EREW)
    >>> brent_sum(machine, range(1024))
    523776
    >>> machine.processors, machine.steps
    (103, 17)
    """
    data = machine.array(values, name="values")
    block = max(1, math.ceil(math.log2(max(2, data.size))))
    nb_pe = (data.size + block - 1) // block
    partial = machine.zeros(nb_pe, data.dtype, name="partial")
    for k in range(block):
        machine.parallel_for(
            nb_pe, accumulate_block, k, block, data, partial
        )
    _tree_sum(machine, partial)
    return int(machine.read(partial)[0])


# ---- produit matrice-vecteur (CREW) -------------------------------------------------


def multiply_cells(pe, columns, matrix, x, products):
    # x[j] est lu par toutes les lignes
    products[pe] = matrix[pe] * x[pe % columns]


def add_row_pairs(pe, stride, columns, cells):
    per_row = (columns + 2 * stride - 1) // (2 * stride)
    row = pe // per_row
    j = 2 * stride * (pe % per_row)
    if j + stride < columns:
        cells[row * columns + j] = (
            cells[row * columns + j] + cells[row * columns + j + stride]
        )


def take_first_of_row(i, columns, cells, result):
    result[i] = cells[i * columns]


def _sum_rows(
    machine: PRAM, cells: PramArray, rows: int, columns: int
) -> PramArray:
    """Somme de chaque ligne d'une matrice ``rows x columns`` rangée par
    lignes."""
    stride = 1
    while stride < columns:
        per_row = (columns + 2 * stride - 1) // (2 * stride)
        machine.parallel_for(
            rows * per_row, add_row_pairs, stride, columns, cells
        )
        stride *= 2
    result = machine.zeros(rows, cells.dtype)
    machine.parallel_for(rows, take_first_of_row, columns, cells, result)
    return result


def matrix_vector(
    machine: PRAM, matrix: np.ndarray, x: Sequence[int]
) -> list[int]:
    """``y = A x`` : ``n x m`` produits en un pas, puis une somme en
    arbre par ligne.

    >>> from unipram import Model, SimulatedPRAM
    >>> matrix_vector(SimulatedPRAM(Model.CREW), np.array([[1, 2, 3], [4, 5, 6]]), [1, 0, 2])
    [7, 16]
    """
    rows, columns = matrix.shape
    a = machine.array(np.ravel(matrix), name="A")
    vector = machine.array(x, a.dtype, name="x")
    products = machine.zeros(a.size, a.dtype, name="products")
    machine.parallel_for(
        a.size, multiply_cells, columns, a, vector, products
    )
    return machine.read(
        _sum_rows(machine, products, rows, columns)
    ).tolist()


# ---- fusion de deux tableaux triés, par co-rang (CREW) -----------------------------


def bisect_step(p, a, b, low, high):
    if low[p] < high[p]:
        middle = (low[p] + high[p]) // 2
        # a[p] : nombre d'éléments de b strictement plus petits
        if p < a.size:
            if b[middle] < a[p]:
                low[p] = middle + 1
            else:
                high[p] = middle
        else:
            # b[q] : nombre d'éléments de a plus petits ou égaux (a passe
            # en premier)
            if a[middle] <= b[p - a.size]:
                low[p] = middle + 1
            else:
                high[p] = middle


def place_merged(p, a, b, low, merged):
    if p < a.size:
        merged[p + low[p]] = a[p]
    else:
        merged[p - a.size + low[p]] = b[p - a.size]


def merge(
    machine: PRAM, a: Sequence[int], b: Sequence[int]
) -> list[int]:
    """Fusion de deux tableaux triés : chaque élément cherche sa place
    par dichotomie.

    L'élément ``a[i]`` va en ``i + r``, où ``r`` est son rang dans ``b``
    (le nombre d'éléments de ``b`` qui le précèdent). Les ``n + m``
    dichotomies avancent en même temps, un pas par itération : ``log m``
    pas. Plusieurs PE lisent la même case ``b[middle]`` : CREW.

    >>> from unipram import Model, SimulatedPRAM
    >>> merge(SimulatedPRAM(Model.CREW), [1, 4, 4, 9], [2, 4, 5])
    [1, 2, 4, 4, 4, 5, 9]
    """
    n, m = len(a), len(b)
    left = machine.array(a, name="a")
    right = machine.array(b, left.dtype, name="b")
    low = machine.zeros(n + m, name="low")
    high = machine.array([m] * n + [n] * m, np.int32, name="high")
    for _ in range(math.ceil(math.log2(max(n, m) + 1))):
        machine.parallel_for(n + m, bisect_step, left, right, low, high)
    merged = machine.zeros(n + m, left.dtype, name="merged")
    machine.parallel_for(n + m, place_merged, left, right, low, merged)
    return machine.read(merged).tolist()


# ---- tri par rang (CREW en O(log n), CRCW fusion en O(1)) ---------------------------


def compare_for_rank(pe, values, before):
    i = pe // values.size
    j = pe % values.size
    if values[j] < values[i] or (values[j] == values[i] and j < i):
        before[pe] = 1  # values[j] passe avant values[i]


def scatter_by_rank(i, values, rank_, sorted_):
    sorted_[rank_[i]] = values[i]


def rank_sort(machine: PRAM, values: Sequence[int]) -> list[int]:
    """Tri par rang : le rang de ``values[i]`` est le nombre de valeurs
    qui le précèdent.

    ``n²`` comparaisons en un pas, une somme en arbre par ligne
    (``log n`` pas), puis un SCATTER. Les égalités sont départagées par
    l'indice : le tri est stable.

    >>> from unipram import Model, SimulatedPRAM
    >>> rank_sort(SimulatedPRAM(Model.CREW), [5, 2, 8, 2, 1])
    [1, 2, 2, 5, 8]
    """
    n = len(values)
    data = machine.array(values, name="values")
    before = machine.zeros(n * n, name="before")
    machine.parallel_for(n * n, compare_for_rank, data, before)
    rank_ = _sum_rows(machine, before, n, n)
    sorted_ = machine.zeros(n, data.dtype, name="sorted")
    machine.parallel_for(n, scatter_by_rank, data, rank_, sorted_)
    return machine.read(sorted_).tolist()


def count_before(pe, values, rank_):
    i = pe // values.size
    j = pe % values.size
    if values[j] < values[i] or (values[j] == values[i] and j < i):
        rank_[i] = 1  # écritures concurrentes fusionnées par addition


def rank_sort_crcw(machine: PRAM, values: Sequence[int]) -> list[int]:
    """Tri par rang en deux pas, sur une machine CRCW en mode fusion
    (addition).

    >>> import operator
    >>> from unipram import MergeWrite, Model, SimulatedPRAM
    >>> machine = SimulatedPRAM(Model.CRCW, MergeWrite(operator.add))
    >>> rank_sort_crcw(machine, [5, 2, 8, 2, 1])
    [1, 2, 2, 5, 8]
    """
    n = len(values)
    data = machine.array(values, name="values")
    rank_ = machine.zeros(n, name="rank")
    machine.parallel_for(n * n, count_before, data, rank_)
    sorted_ = machine.zeros(n, data.dtype, name="sorted")
    machine.parallel_for(n, scatter_by_rank, data, rank_, sorted_)
    return machine.read(sorted_).tolist()
