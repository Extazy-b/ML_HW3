from collections.abc import Callable, Iterable
from typing import TypedDict

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.engines.classification import ClassificationEngine
from src.training.trainer import Trainer
from src.training.validator import ValidationMetrics, Validator


class TrainingHistoryEntry(TypedDict):
    """Metrics collected during one training epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float


def run_training(
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    validation_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    epochs: int,
    optimizer_factory: Callable[
        [Iterable[nn.Parameter]],
        torch.optim.Optimizer,
    ],
    criterion: nn.Module,
    device: torch.device | str,
    test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[nn.Module, list[TrainingHistoryEntry], ValidationMetrics | None]:
    """
    Run a complete model training experiment.

    Args:
        model: Model to train.
        train_loader: DataLoader for training data.
        validation_loader: DataLoader for validation data.
        epochs: Number of training epochs.
        optimizer_factory: Factory used to create the optimizer.
        criterion: Loss function.
        device: Device used for computations.
        test_loader: Optional DataLoader for final model evaluation.

    Returns:
        Trained model, training history and optional test metrics.
    """
    if epochs <= 0:
        raise ValueError("The number of epochs must be positive.")

    device = torch.device(device)
    model = model.to(device)

    optimizer = optimizer_factory(model.parameters())

    engine = ClassificationEngine(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )

    trainer = Trainer(
        engine=engine,
        train_loader=train_loader,
    )

    validator = Validator(
        engine=engine,
        data_loader=validation_loader,
    )

    history: list[TrainingHistoryEntry] = []

    for epoch in range(1, epochs + 1):
        train_metrics = trainer.train_epoch()
        validation_metrics = validator.validate()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
            }
        )

    test_metrics = None

    if test_loader is not None:
        test_validator = Validator(
            engine=engine,
            data_loader=test_loader,
        )
        test_metrics = test_validator.validate()

    return model, history, test_metrics
