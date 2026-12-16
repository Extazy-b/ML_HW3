from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.data.mnist import MNISTDataset


@pytest.fixture
def mnist_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> MNISTDataset:
    """Create an MNISTDataset backed by a local test implementation."""

    class FakeMNIST(Dataset[tuple[torch.Tensor, int]]):
        def __init__(
            self,
            root: str,
            train: bool,
            transform: Callable[[Image.Image], torch.Tensor] | None = None,
            download: bool = False,
        ) -> None:
            self.size = 60_000 if train else 10_000
            self.transform = transform

        def __len__(self) -> int:
            return self.size

        def __getitem__(
            self,
            index: int,
        ) -> tuple[torch.Tensor, int]:
            image_array = np.full(
                (28, 28),
                fill_value=index % 256,
                dtype=np.uint8,
            )
            image = Image.fromarray(image_array)

            if self.transform is not None:
                transformed_image = self.transform(image)
                assert isinstance(transformed_image, torch.Tensor)
                image_tensor = transformed_image
            else:
                image_tensor = (
                    torch.from_numpy(np.array(image_array, copy=True))
                    .unsqueeze(0)
                    .float()
                    / 255.0
                )

            return image_tensor, index % 10

    monkeypatch.setattr(
        "src.data.mnist.datasets.MNIST",
        FakeMNIST,
    )

    return MNISTDataset(
        root=str(tmp_path),
        validation_size=6_000,
        mean=0.1307,
        std=0.3081,
        random_seed=42,
        download=False,
    )


@pytest.fixture
def classification_loaders() -> dict[
    str, DataLoader[tuple[torch.Tensor, torch.Tensor]]
]:
    """Create small synthetic classification DataLoaders."""

    generator = torch.Generator().manual_seed(42)

    images = torch.randn(
        64,
        1,
        28,
        28,
        generator=generator,
    )
    labels = torch.randint(
        low=0,
        high=10,
        size=(64,),
        generator=generator,
    )

    dataset = TensorDataset(images, labels)

    return cast(
        dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]],
        {
            "train": DataLoader(dataset, batch_size=16, shuffle=True),
            "validation": DataLoader(dataset, batch_size=16),
            "test": DataLoader(dataset, batch_size=16),
        },
    )
