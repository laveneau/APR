"""Vos noyaux sont-ils plus rapides que NumPy ?

    python benchmark.py
    python benchmark.py --images 20000

La durée du GPU ne compte ni la compilation ni les transferts. Sur le simulateur
(sim), les durées n'ont aucun sens. Pour mesurer l'apprentissage, utilisez
``train.py``.
"""

from __future__ import annotations

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from exo6 import Exercise6
from exo7 import Exercise7
from opp.gpu_benchmark import compare_with_numpy
from student.exo1 import ConvReluWork
from student.exo2 import MaxPoolWork
from student.exo3 import DenseForwardWork
from student.exo6 import ReluWork
from student.exo7 import DenseBackwardWork

if __name__ == "__main__":
    compare_with_numpy([
        Exercise1("1 (convolution et ReLU)", ConvReluWork()),
        Exercise2("2 (max-pooling)", MaxPoolWork()),
        Exercise3("3 (couche dense)", DenseForwardWork()),
        Exercise6("6 (couche ReLU)", ReluWork()),
        Exercise7("7 (gradient d'une couche dense)", DenseBackwardWork()),
    ], "--images", "5000")
