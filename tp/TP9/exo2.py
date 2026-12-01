"""Exercice 2 : un histogramme avec des opérations atomiques en mémoire globale.

    python exo2.py --image images/portrait.jpg --output histogramme.png
"""

from __future__ import annotations

from equalization_exercise import HistogramExercise
from opp.exercise import run_as_script


class Exercise2(HistogramExercise):
    """Vérifie l'histogramme, avec les opérations atomiques globales."""

    def launches(self, size):
        """Un seul calcul : votre patron."""
        return {"votre patron": lambda inputs, results: self.student(*inputs, *results)}



if __name__ == "__main__":
    from student.exo2 import AtomicHistogramWork

    run_as_script(Exercise2("2 (histogramme global)", AtomicHistogramWork()))
