from collections.abc import Sized
from pathlib import Path
from typing import cast

import pytest
import torch
from torch.utils.data import Subset

from src.data.loader import MNISTDataLoaders
from src.data.mnist import MNISTDataset


def test_dataset_sizes(mnist_dataset: MNISTDataset) -> None:
    train_dataset = cast(Sized, mnist_dataset.get_train_dataset())
    validation_dataset = cast(
        Sized,
        mnist_dataset.get_validation_dataset(),
    )
    test_dataset = cast(Sized, mnist_dataset.get_test_dataset())

    assert len(train_dataset) == 54_000
    assert len(validation_dataset) == 6_000
    assert len(test_dataset) == 10_000


def test_dataset_split_is_reproducible(
    mnist_dataset: MNISTDataset,
    tmp_path: Path,
) -> None:
    another_dataset = MNISTDataset(
        root=str(tmp_path),
        validation_size=6_000,
        mean=0.1307,
        std=0.3081,
        random_seed=42,
        download=False,
    )

    train_dataset = cast(
        Subset[tuple[torch.Tensor, int]],
        mnist_dataset.get_train_dataset(),
    )
    another_train_dataset = cast(
        Subset[tuple[torch.Tensor, int]],
        another_dataset.get_train_dataset(),
    )

    validation_dataset = cast(
        Subset[tuple[torch.Tensor, int]],
        mnist_dataset.get_validation_dataset(),
    )
    another_validation_dataset = cast(
        Subset[tuple[torch.Tensor, int]],
        another_dataset.get_validation_dataset(),
    )

    assert train_dataset.indices == another_train_dataset.indices
    assert validation_dataset.indices == another_validation_dataset.indices


def test_dataset_split_has_no_intersections(
    mnist_dataset: MNISTDataset,
) -> None:
    train_dataset = cast(
        Subset[tuple[torch.Tensor, int]],
        mnist_dataset.get_train_dataset(),
    )
    validation_dataset = cast(
        Subset[tuple[torch.Tensor, int]],
        mnist_dataset.get_validation_dataset(),
    )

    train_indices = set(train_dataset.indices)
    validation_indices = set(validation_dataset.indices)

    assert train_indices.isdisjoint(validation_indices)
    assert train_indices | validation_indices == set(range(60_000))


def test_dataset_transforms(mnist_dataset: MNISTDataset) -> None:
    image, label = mnist_dataset.get_train_dataset()[0]

    assert image.shape == (1, 28, 28)
    assert image.dtype == torch.float32
    assert isinstance(label, int)


def test_dataloaders_batch_properties(
    mnist_dataset: MNISTDataset,
) -> None:
    loaders = MNISTDataLoaders(
        dataset=mnist_dataset,
        batch_size=128,
        num_workers=0,
        pin_memory=False,
    )

    for loader in (
        loaders.get_train_loader(),
        loaders.get_validation_loader(),
        loaders.get_test_loader(),
    ):
        images, labels = next(iter(loader))

        assert images.shape == (128, 1, 28, 28)
        assert labels.shape == (128,)
        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64


def test_dataloaders_batch_counts(
    mnist_dataset: MNISTDataset,
) -> None:
    loaders = MNISTDataLoaders(
        dataset=mnist_dataset,
        batch_size=128,
        num_workers=0,
        pin_memory=False,
    )

    assert len(loaders.get_train_loader()) == 422
    assert len(loaders.get_validation_loader()) == 47
    assert len(loaders.get_test_loader()) == 79


def test_dataloaders_reject_invalid_batch_size(
    mnist_dataset: MNISTDataset,
) -> None:
    with pytest.raises(ValueError):
        MNISTDataLoaders(
            dataset=mnist_dataset,
            batch_size=0,
            num_workers=0,
            pin_memory=False,
        )


def test_dataloaders_reject_negative_workers(
    mnist_dataset: MNISTDataset,
) -> None:
    with pytest.raises(ValueError):
        MNISTDataLoaders(
            dataset=mnist_dataset,
            batch_size=128,
            num_workers=-1,
            pin_memory=False,
        )
