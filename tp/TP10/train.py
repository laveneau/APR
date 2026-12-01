"""Entraîne un réseau avec vos exercices.

    python train.py
    python train.py --model mlp --epochs 10
    python train.py --shift 1 2 4
    python train.py --device sim --training 50 --test 20 --epochs 1
"""

from __future__ import annotations

import sys

from models import ConvolutionModel, PerceptronModel
from student.exo1 import ConvReluWork
from student.exo2 import MaxPoolWork
from student.exo3 import DenseForwardWork
from student.exo4 import NetworkWork
from student.exo6 import ReluWork
from student.exo7 import DenseBackwardWork
from training import TrainingProgram

MODELS = {
    "conv": ConvolutionModel(ConvReluWork(), MaxPoolWork(), DenseForwardWork(),
                             DenseBackwardWork()),
    "mlp": PerceptronModel(DenseForwardWork(), ReluWork(), DenseBackwardWork()),
}

if __name__ == "__main__":
    sys.exit(TrainingProgram(MODELS, NetworkWork()).main())
