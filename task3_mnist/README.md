# MNIST classifier

`DigitClassifier` recognises a digit on a 28x28x1 image with one of three algorithms. The input and output are the same for all of them.

| Algorithm | Model | Input that the model receives |
|---|---|---|
| `cnn` | Convolutional neural network (PyTorch) | 28x28x1 tensor |
| `rf` | Random forest (scikit-learn) | 1-d array of 784 pixels |
| `rand` | Random digit | 10x10 center crop |

The models are not trained, because the task leaves training out.

## Setup

Python 3.12 or newer is required. Run all commands from this folder.

```
python -m venv .venv
# Windows
.venv\Scripts\activate 
# Linux and macOS        
source .venv/bin/activate      
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from digit_classifier import DigitClassifier

image = np.random.randint(0, 256, size=(28, 28, 1), dtype=np.uint8)

classifier = DigitClassifier("cnn")
digit = classifier.predict(image)
```

Pixels can be integers from 0 to 255 or floats from 0 to 1.

## Structure

| File | Content |
|---|---|
| `digit_classifier/interface.py` | `DigitClassificationInterface`, which all models implement |
| `digit_classifier/cnn.py`, `random_forest.py`, `random_model.py` | The three models |
| `digit_classifier/classifier.py` | `DigitClassifier` and the list of available models |

`DigitClassifier.predict` checks the image and scales its pixels to the range 0 to 1. It then calls two methods of the selected model: `preprocess` converts the image to the input the model needs, and `predict` returns the digit.

## Adding a model

1. Create a class that implements both methods of the interface:

   ```python
   class MyModel(DigitClassificationInterface):
       def preprocess(self, image):
           return image.reshape(784)

       def predict(self, model_input):
           return 7
   ```

2. Add it to `MODELS` in `digit_classifier/classifier.py`:

   ```python
   "my_model": MyModel,
   ```
