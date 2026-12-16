import torch
from torch import nn

from src.engines.classification import ClassificationEngine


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


def create_batch() -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.randn(8, 1, 28, 28)
    labels = torch.randint(0, 10, (8,))

    return images, labels


def test_train_step_returns_metrics() -> None:
    engine = create_engine()
    images, labels = create_batch()

    metrics = engine.train_step(images, labels)

    assert isinstance(metrics["loss"], float)
    assert isinstance(metrics["correct"], int)
    assert metrics["total"] == 8

    assert metrics["loss"] >= 0
    assert 0 <= metrics["correct"] <= 8


def test_train_step_updates_parameters() -> None:
    engine = create_engine()
    images, labels = create_batch()

    parameters_before = [
        parameter.detach().clone() for parameter in engine.model.parameters()
    ]

    engine.train_step(images, labels)

    parameters_after = list(engine.model.parameters())

    assert any(
        not torch.equal(before, after)
        for before, after in zip(parameters_before, parameters_after)
    )


def test_train_step_sets_training_mode() -> None:
    engine = create_engine()
    images, labels = create_batch()

    engine.model.eval()
    engine.train_step(images, labels)

    assert engine.model.training


def test_evaluate_step_returns_metrics() -> None:
    engine = create_engine()
    images, labels = create_batch()

    metrics = engine.evaluate_step(images, labels)

    assert isinstance(metrics["loss"], float)
    assert isinstance(metrics["correct"], int)
    assert metrics["total"] == 8

    assert metrics["loss"] >= 0
    assert 0 <= metrics["correct"] <= 8


def test_evaluate_step_does_not_update_parameters() -> None:
    engine = create_engine()
    images, labels = create_batch()

    parameters_before = [
        parameter.detach().clone() for parameter in engine.model.parameters()
    ]

    engine.evaluate_step(images, labels)

    parameters_after = list(engine.model.parameters())

    assert all(
        torch.equal(before, after)
        for before, after in zip(parameters_before, parameters_after)
    )


def test_evaluate_step_sets_evaluation_mode() -> None:
    engine = create_engine()
    images, labels = create_batch()

    engine.model.train()
    engine.evaluate_step(images, labels)

    assert not engine.model.training
