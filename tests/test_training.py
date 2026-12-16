import pytest
import torch
from torch import nn

from src.engines.classification import ClassificationEngine
from src.runners.train import run_training
from src.training.trainer import Trainer
from src.training.validator import Validator


def create_engine() -> ClassificationEngine:
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 10),
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
    )

    return ClassificationEngine(
        model=model,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )


def test_trainer_runs_epoch(
    classification_loaders,
) -> None:
    engine = create_engine()

    trainer = Trainer(
        engine=engine,
        train_loader=classification_loaders["train"],
    )

    metrics = trainer.train_epoch()

    assert metrics["loss"] >= 0
    assert 0 <= metrics["accuracy"] <= 1


def test_validator_returns_metrics(
    classification_loaders,
) -> None:
    engine = create_engine()

    validator = Validator(
        engine=engine,
        data_loader=classification_loaders["validation"],
    )

    metrics = validator.validate()

    assert metrics["loss"] >= 0
    assert 0 <= metrics["accuracy"] <= 1


def test_run_training_returns_history(
    classification_loaders,
) -> None:
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 10),
    )

    trained_model, history, test_metrics = run_training(
        model=model,
        train_loader=classification_loaders["train"],
        validation_loader=classification_loaders["validation"],
        epochs=2,
        optimizer_factory=lambda parameters: torch.optim.SGD(
            parameters,
            lr=0.01,
        ),
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )

    assert isinstance(trained_model, nn.Module)
    assert len(history) == 2
    assert test_metrics is None

    for epoch_metrics in history:
        assert epoch_metrics["train_loss"] >= 0
        assert epoch_metrics["validation_loss"] >= 0

        assert 0 <= epoch_metrics["train_accuracy"] <= 1
        assert 0 <= epoch_metrics["validation_accuracy"] <= 1


def test_run_training_evaluates_test_dataset(
    classification_loaders,
) -> None:
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 10),
    )

    _, _, test_metrics = run_training(
        model=model,
        train_loader=classification_loaders["train"],
        validation_loader=classification_loaders["validation"],
        test_loader=classification_loaders["test"],
        epochs=1,
        optimizer_factory=lambda parameters: torch.optim.SGD(
            parameters,
            lr=0.01,
        ),
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )

    assert test_metrics is not None
    assert test_metrics["loss"] >= 0
    assert 0 <= test_metrics["accuracy"] <= 1


def test_run_training_rejects_invalid_epochs(
    classification_loaders,
) -> None:
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 10),
    )

    with pytest.raises(ValueError):
        run_training(
            model=model,
            train_loader=classification_loaders["train"],
            validation_loader=classification_loaders["validation"],
            epochs=0,
            optimizer_factory=lambda parameters: torch.optim.SGD(
                parameters,
                lr=0.01,
            ),
            criterion=nn.CrossEntropyLoss(),
            device="cpu",
        )
