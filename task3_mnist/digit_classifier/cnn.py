import numpy as np
import torch
from torch import nn

from .interface import DigitClassificationInterface


class CnnModel(DigitClassificationInterface):
    """A small convolutional network. Its input is a 28x28x1 tensor.

    The weights are random because training is outside the scope of the task, so
    the predicted digits makes no sense.
    """

    def __init__(self) -> None:
        self._network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )
        self._network.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Return the image as a tensor of shape (28, 28, 1)."""
        return torch.tensor(image)

    def predict(self, model_input: torch.Tensor) -> int:
        """Return the digit with the highest score."""
        batch = model_input.permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            scores = self._network(batch)
        return int(scores.argmax())
