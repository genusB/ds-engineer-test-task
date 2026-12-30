import numpy as np

from .cnn import CnnModel
from .interface import DigitClassificationInterface
from .random_forest import RandomForestModel
from .random_model import RandomModel

IMAGE_SHAPE = (28, 28, 1)

MODELS: dict[str, type[DigitClassificationInterface]] = {
    "cnn": CnnModel,
    "rf": RandomForestModel,
    "rand": RandomModel,
}


class DigitClassifier:
    """Classifies digit images with the chosen algorithm.

    The input and output of ``predict`` are the same for every algorithm.

    Args:
        algorithm: "cnn", "rf" or "rand".

    Raises:
        ValueError: if the algorithm is unknown.
    """

    def __init__(self, algorithm: str) -> None:
        if algorithm not in MODELS:
            raise ValueError(f"Unknown algorithm {algorithm!r}, choose from: {', '.join(MODELS)}")
        self._model = MODELS[algorithm]()

    def train(self, images: np.ndarray, labels: np.ndarray) -> None:
        """Training is outside the scope of the task."""
        raise NotImplementedError("Training is not implemented")

    def predict(self, image: np.ndarray) -> int:
        """Return the digit (0-9) shown on one image.

        Args:
            image: array of shape (28, 28, 1). Pixels are either integers from 0
                to 255, as in the MNIST files, or floats from 0 to 1.

        Raises:
            ValueError: if the image has a different shape.
        """
        image = np.asarray(image)
        if image.shape != IMAGE_SHAPE:
            raise ValueError(f"Expected an image of shape {IMAGE_SHAPE}, got {image.shape}")

        if np.issubdtype(image.dtype, np.integer):
            image = image / 255
        image = image.astype(np.float32)

        return self._model.predict(self._model.preprocess(image))
