from typing import TypedDict

import torch
from torch import nn


class StepMetrics(TypedDict):
    """Metrics returned after processing a single batch."""

    loss: float
    correct: int
    total: int


class ClassificationEngine:
    """Executes training and evaluation steps for classification models."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device | str,
    ) -> None:
        """
        Initialize the classification engine.

        Args:
            model: Neural network to train or evaluate.
            optimizer: Optimizer used to update model parameters.
            criterion: Loss function.
            device: Device on which computations are performed.
        """
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)

    def train_step(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> StepMetrics:
        """
        Perform one training step on a batch.

        Returns:
            Loss, number of correct predictions and batch size.
        """
        self.model.train()

        images = images.to(self.device)
        labels = labels.to(self.device)

        self.optimizer.zero_grad(set_to_none=True)

        outputs = self.model(images)
        loss = self.criterion(outputs, labels)

        loss.backward()
        self.optimizer.step()

        predictions = outputs.argmax(dim=1)
        correct = (predictions == labels).sum().item()

        return {
            "loss": loss.item(),
            "correct": correct,
            "total": labels.size(0),
        }

    @torch.no_grad()
    def evaluate_step(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> StepMetrics:
        """
        Evaluate one batch without updating model parameters.

        Returns:
            Loss, number of correct predictions and batch size.
        """
        self.model.eval()

        images = images.to(self.device)
        labels = labels.to(self.device)

        outputs = self.model(images)
        loss = self.criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)
        correct = (predictions == labels).sum().item()

        return {
            "loss": loss.item(),
            "correct": correct,
            "total": labels.size(0),
        }
