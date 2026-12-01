"""Vos programmes sont-ils plus rapides que NumPy ?

    python benchmark.py
    python benchmark.py --width 8192 --height 8192
    python benchmark.py --image images/portrait.jpg

La durée du GPU ne compte ni la compilation ni les transferts de l'image. Elle
compte l'allocation des tableaux temporaires. Sur le simulateur (sim), les durées
n'ont aucun sens.
"""

from __future__ import annotations

from exo1 import Exercise1
from exo2 import Exercise2
from exo3 import Exercise3
from exo4 import Exercise4
from exo5 import Exercise5
from exo6 import Exercise6
from exo7 import Exercise7
from exo8 import Exercise8
from opp.gpu_benchmark import compare_with_numpy
from student.exo1 import SplitWork
from student.exo2 import AtomicHistogramWork
from student.exo3 import BlockHistogramWork
from student.exo4 import TransformWork
from student.exo5 import EqualizerWork
from student.exo6 import FastEqualizerWork
from student.exo7 import BlendedEqualizerWork
from student.exo8 import WeightedEqualizerWork

if __name__ == "__main__":
    compare_with_numpy([
        Exercise1("1 (de RGB à HSV)", SplitWork()),
        Exercise2("2 (histogramme global)", AtomicHistogramWork()),
        Exercise3("3 (histogramme par blocs)", BlockHistogramWork()),
        Exercise4("4 (table de l'égalisation)", TransformWork()),
        Exercise5("5 (égalisation)", EqualizerWork()),
        Exercise6("6 (égalisation sans H ni S)", FastEqualizerWork()),
        Exercise7("7 (méthode AHE)", BlendedEqualizerWork()),
        Exercise8("8 (méthode WHE)", WeightedEqualizerWork()),
    ], "--width", "4096", "--height", "4096")
