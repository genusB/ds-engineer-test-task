import numpy as np

from .interface import DigitClassificationInterface


class RandomModel(DigitClassificationInterface):
    """Returns a random digit. Its input is the 10x10 center crop of the image."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng()

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Return the center of the image as an array of shape (10, 10)."""
        return image[9:19, 9:19, 0]

    def predict(self, model_input: np.ndarray) -> int:
        """Return a random digit. The input is not used."""
        return int(self._rng.integers(10))
