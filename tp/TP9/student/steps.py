"""Les étapes utilisées par l'égalisation (exercices 5 à 8).

Pour essayer votre histogramme ou votre table, modifiez seulement ce fichier.
"""

from __future__ import annotations

from provided_steps import CourseHistogram, CourseTransform


def histogram_step():
    """S'utilise ainsi : ``histogram_step()(value, counts)``."""
    return CourseHistogram()


def transform_step():
    """S'utilise ainsi : ``transform_step()(counts, table)``."""
    return CourseTransform()
