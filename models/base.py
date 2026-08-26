
from abc import ABC, abstractmethod


class BaseLifePredictionModel(ABC):
    """Base class for remaining-useful-life prediction models."""

    @abstractmethod
    def __init__(self, configs):
        """Initialize the model."""
        pass

    @abstractmethod
    def build_model(self):
        """Build the model architecture."""
        pass

    @abstractmethod
    def forward(self, x):
        """Forward pass."""
        pass

    @abstractmethod
    def get_model_name(self):
        """Return the model name."""
        pass
