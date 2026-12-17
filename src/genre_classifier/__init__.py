"""Album cover → music genre classification."""

from genre_classifier.labels import GENRES
from genre_classifier.predictor import Predictor

__all__ = ["GENRES", "Predictor"]
__version__ = "2.0.0"
