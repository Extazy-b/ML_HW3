import csv
import json
import logging
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.loader import Batch, MNISTDataLoaders
from src.data.mnist import MNISTDataset
from src.engines.classification import ClassificationEngine
from src.models.cnn import CNN
from src.models.fcn import FCN
from src.runners.train import TrainingHistoryEntry, run_training
from src.training.validator import ValidationMetrics, Validator

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
RESULTS_ROOT = PROJECT_ROOT / "results"

CHECKPOINTS_DIR = RESULTS_ROOT / "checkpoints"
METRICS_DIR = RESULTS_ROOT / "metrics"
LOGS_DIR = RESULTS_ROOT / "logs"


# Experiment parameters
RANDOM_SEED = 42
EPOCHS = 10

BATCH_SIZE = 128
NUM_WORKERS = 0
PIN_MEMORY = False

VALIDATION_SIZE = 6_000
NORMALIZATION_MEAN = 0.1307
NORMALIZATION_STD = 0.3081

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)


def configure_logging() -> logging.Logger:
    """Configure console and file logging."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        LOGS_DIR / "training.log",
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logging.getLogger(__name__)


def save_history(
    history: list[TrainingHistoryEntry],
    path: Path,
) -> None:
    """Save epoch metrics to a CSV file."""
    if not history:
        raise ValueError("Cannot save an empty training history.")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(history)


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Save model parameters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader[Batch],
    criterion: nn.Module,
    device: torch.device,
) -> ValidationMetrics:
    """Evaluate a trained model on the test dataset."""
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    engine = ClassificationEngine(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )

    validator = Validator(
        engine=engine,
        data_loader=test_loader,
    )

    return validator.validate()


def main() -> None:
    """Run the complete MNIST training experiment."""
    set_seed(RANDOM_SEED)

    logger = configure_logging()

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    logger.info("Starting MNIST experiment.")
    logger.info("Device: %s", device)
    logger.info("PyTorch version: %s", torch.__version__)

    # Dataset and DataLoaders
    dataset = MNISTDataset(
        root=str(DATA_ROOT),
        validation_size=VALIDATION_SIZE,
        mean=NORMALIZATION_MEAN,
        std=NORMALIZATION_STD,
        random_seed=RANDOM_SEED,
        download=True,
    )

    train_generator = torch.Generator().manual_seed(RANDOM_SEED)

    loaders = MNISTDataLoaders(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        generator=train_generator,
    )

    train_loader = loaders.get_train_loader()
    validation_loader = loaders.get_validation_loader()
    test_loader = loaders.get_test_loader()

    logger.info(
        "Dataset sizes | train=%d | validation=%d | test=%d",
        dataset.train_size,
        dataset.validation_size,
        dataset.test_size,
    )

    logger.info(
        "DataLoaders | train_batches=%d | validation_batches=%d | test_batches=%d",
        len(train_loader),
        len(validation_loader),
        len(test_loader),
    )

    # Models
    fcn = FCN()
    cnn_relu = CNN(activation=nn.ReLU)
    cnn_gelu = CNN(activation=nn.GELU)

    # Use identical initial weights for the activation comparison.
    cnn_gelu.load_state_dict(cnn_relu.state_dict())

    models: dict[str, nn.Module] = {
        "fcn": fcn,
        "cnn_relu": cnn_relu,
        "cnn_gelu": cnn_gelu,
    }

    criterion = nn.CrossEntropyLoss()

    experiment_metadata: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "random_seed": RANDOM_SEED,
        "device": str(device),
        "torch_version": torch.__version__,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "Adam",
        "criterion": "CrossEntropyLoss",
        "validation_size": VALIDATION_SIZE,
        "normalization": {
            "mean": NORMALIZATION_MEAN,
            "std": NORMALIZATION_STD,
        },
        "models": {},
    }

    # Train models sequentially.
    for model_name, model in models.items():
        logger.info("=" * 72)
        logger.info("Training model: %s", model_name)

        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        logger.info("Trainable parameters: %d", parameter_count)

        # Reset the sampler generator to use the same batch order.
        train_generator.manual_seed(RANDOM_SEED)

        trained_model, history, _ = run_training(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            epochs=EPOCHS,
            optimizer_factory=lambda parameters: torch.optim.Adam(
                parameters,
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            ),
            criterion=criterion,
            device=device,
        )

        save_history(
            history,
            METRICS_DIR / f"{model_name}.csv",
        )

        save_checkpoint(
            trained_model,
            CHECKPOINTS_DIR / f"{model_name}.pth",
        )

        experiment_metadata["models"][model_name] = {
            "trainable_parameters": parameter_count,
            "checkpoint": f"checkpoints/{model_name}.pth",
            "metrics": f"metrics/{model_name}.csv",
        }

        logger.info("Finished training: %s", model_name)

    # Evaluate all models on the test dataset only after training.
    logger.info("=" * 72)
    logger.info("Starting final test evaluation.")

    test_results: dict[str, ValidationMetrics] = {}

    for model_name, model in models.items():
        logger.info("Evaluating model: %s", model_name)

        metrics = evaluate_model(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
        )

        test_results[model_name] = metrics

        logger.info(
            "%s | test_loss=%.4f | test_accuracy=%.4f",
            model_name,
            metrics["loss"],
            metrics["accuracy"],
        )

    experiment_metadata["test_metrics"] = test_results
    experiment_metadata["finished_at"] = datetime.now(UTC).isoformat()

    metadata_path = METRICS_DIR / "experiment.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            experiment_metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("=" * 72)
    logger.info("Experiment completed successfully.")
    logger.info("Metrics saved to: %s", METRICS_DIR)
    logger.info("Checkpoints saved to: %s", CHECKPOINTS_DIR)


if __name__ == "__main__":
    main()
