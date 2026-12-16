from torch import Generator
from torch.utils.data import Subset, random_split
from torchvision import datasets, transforms


class MNISTDataset:
    """Loads and prepares the MNIST dataset."""

    def __init__(
        self,
        root: str,
        validation_size: int,
        mean: float,
        std: float,
        random_seed: int,
        download: bool = True,
    ) -> None:
        """
        Initialize MNIST datasets.

        Args:
            root: Directory where MNIST data is stored.
            validation_size: Number of samples allocated for validation.
            mean: Mean value used for image normalization.
            std: Standard deviation used for image normalization.
            random_seed: Seed used for reproducible dataset splitting.
            download: Whether to download the dataset if necessary.
        """
        if validation_size <= 0:
            raise ValueError("Validation size must be positive.")

        if std <= 0:
            raise ValueError("Standard deviation must be positive.")

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,)),
            ]
        )

        train_dataset = datasets.MNIST(
            root=root,
            train=True,
            transform=self.transform,
            download=download,
        )

        self.test_dataset: datasets.MNIST = datasets.MNIST(
            root=root,
            train=False,
            transform=self.transform,
            download=download,
        )

        if validation_size >= len(train_dataset):
            raise ValueError(
                "Validation size must be smaller than the training dataset."
            )

        train_size = len(train_dataset) - validation_size

        generator = Generator().manual_seed(random_seed)

        train_subset, validation_subset = random_split(
            train_dataset,
            [train_size, validation_size],
            generator=generator,
        )

        self.train_dataset: Subset = train_subset
        self.validation_dataset: Subset = validation_subset

    @property
    def train_size(self) -> int:
        return len(self.train_dataset)

    @property
    def validation_size(self) -> int:
        return len(self.validation_dataset)

    @property
    def test_size(self) -> int:
        return len(self.test_dataset)

    def get_train_dataset(self) -> Subset:
        """Return the training dataset."""
        return self.train_dataset

    def get_validation_dataset(self) -> Subset:
        """Return the validation dataset."""
        return self.validation_dataset

    def get_test_dataset(self) -> datasets.MNIST:
        """Return the test dataset."""
        return self.test_dataset
