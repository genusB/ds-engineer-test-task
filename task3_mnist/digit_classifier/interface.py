from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class DigitClassificationInterface(ABC):
    """A model that recognises a handwritten digit.

    Models need their input in different forms, so each one has two steps:
    ``preprocess`` turns the common image format into the model's own input, and
    ``predict`` classifies that input. DigitClassifier calls both in turn.
    """

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> Any:
        """Convert an image to the input format of this model.

        Args:
            image: float32 array of shape (28, 28, 1) with pixels from 0 to 1.
        """

    @abstractmethod
    def predict(self, model_input: Any) -> int:
        """Return the digit (0-9) for an input made by ``preprocess``."""
