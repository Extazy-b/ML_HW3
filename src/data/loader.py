import torch
from torch.utils.data import DataLoader

from src.data.mnist import MNISTDataset


class MNISTDataLoaders:
    """Creates DataLoaders for MNIST datasets."""

    def __init__(
        self,
        dataset: MNISTDataset,
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
    ) -> None:
        """
        Initialize DataLoaders for training, validation and testing.

        Args:
            dataset: Prepared MNIST datasets.
            batch_size: Number of samples in each batch.
            num_workers: Number of subprocesses used for data loading.
            pin_memory: Whether to use pinned memory for data transfer.
        """
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if num_workers < 0:
            raise ValueError("Number of workers cannot be negative.")

        self.train_loader = DataLoader(
            dataset=dataset.get_train_dataset(),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        self.validation_loader = DataLoader(
            dataset=dataset.get_validation_dataset(),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        self.test_loader = DataLoader(
            dataset=dataset.get_test_dataset(),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    def get_train_loader(
        self,
    ) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        """Return the training DataLoader."""
        return self.train_loader

    def get_validation_loader(
        self,
    ) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        """Return the validation DataLoader."""
        return self.validation_loader

    def get_test_loader(
        self,
    ) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        """Return the test DataLoader."""
        return self.test_loader
