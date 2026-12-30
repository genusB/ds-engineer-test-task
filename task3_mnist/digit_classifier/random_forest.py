import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .interface import DigitClassificationInterface


class RandomForestModel(DigitClassificationInterface):
    """A random forest. Its input is a 1-d array of 784 pixels.

    scikit-learn refuses to predict with a forest that was never fitted. Training
    is outside the scope of the task, so the forest is fitted on random noise.
    """

    def __init__(self) -> None:
        noise = np.random.default_rng(0).random((100, 784), dtype=np.float32)
        labels = np.arange(100) % 10
        self._forest = RandomForestClassifier(n_estimators=10, random_state=0)
        self._forest.fit(noise, labels)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Return the pixels row by row as an array of shape (784,)."""
        return image.reshape(784)

    def predict(self, model_input: np.ndarray) -> int:
        """Return the digit chosen by the forest."""
        return int(self._forest.predict(model_input.reshape(1, -1))[0])
