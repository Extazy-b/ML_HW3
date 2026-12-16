from typing import TypedDict

import torch
from torch.utils.data import DataLoader

from src.engines.classification import ClassificationEngine


class EpochMetrics(TypedDict):
    """Metrics collected during one training epoch."""

    loss: float
    accuracy: float


class Trainer:
    """Executes one training epoch."""

    def __init__(
        self,
        engine: ClassificationEngine,
        train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """
        Initialize the trainer.

        Args:
            engine: Classification engine used for batch processing.
            train_loader: DataLoader providing training batches.
        """
        self.engine = engine
        self.train_loader = train_loader

    def train_epoch(self) -> EpochMetrics:
        """
        Train the model for one epoch.

        Returns:
            Average loss and accuracy across all samples.
        """
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in self.train_loader:
            batch_metrics = self.engine.train_step(images, labels)

            batch_size = batch_metrics["total"]

            total_loss += batch_metrics["loss"] * batch_size
            total_correct += batch_metrics["correct"]
            total_samples += batch_size

        if total_samples == 0:
            raise ValueError("Cannot train on an empty dataset.")

        return {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples,
        }
