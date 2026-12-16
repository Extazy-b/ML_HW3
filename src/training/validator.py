from typing import TypedDict

import torch
from torch.utils.data import DataLoader

from src.engines.classification import ClassificationEngine


class ValidationMetrics(TypedDict):
    """Metrics collected during validation."""

    loss: float
    accuracy: float


class Validator:
    """Evaluates a classification model on a given dataset."""

    def __init__(
        self,
        engine: ClassificationEngine,
        data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """
        Initialize the validator.

        Args:
            engine: Classification engine used for batch evaluation.
            data_loader: DataLoader providing evaluation batches.
        """
        self.engine = engine
        self.data_loader = data_loader

    def validate(self) -> ValidationMetrics:
        """
        Evaluate the model on the entire dataset.

        Returns:
            Average loss and accuracy across all samples.
        """
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in self.data_loader:
            batch_metrics = self.engine.evaluate_step(images, labels)

            batch_size = batch_metrics["total"]

            total_loss += batch_metrics["loss"] * batch_size
            total_correct += batch_metrics["correct"]
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Cannot validate on an empty dataset.")

        return {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples,
        }
