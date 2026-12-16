import torch
from torch import nn


class CNN(nn.Module):
    """Convolutional Neural Network."""

    def __init__(
        self,
        input_channels: int = 1,
        conv_channels: tuple[int, int] = (32, 64),
        kernel_size: int = 3,
        pool_size: int = 2,
        input_size: tuple[int, int] = (28, 28),
        hidden_features: int = 128,
        num_classes: int = 10,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        """
        Initialize the convolutional neural network.

        Args:
            input_channels: Number of input image channels.
            conv_channels: Number of output channels in convolutional layers.
            kernel_size: Size of convolutional kernels.
            pool_size: Size of max pooling kernels.
            input_size: Height and width of input images.
            hidden_features: Number of neurons in the hidden linear layer.
            num_classes: Number of output classes.
            activation: Activation function used between layers.
        """
        super().__init__()

        if input_channels <= 0:
            raise ValueError("Input channels must be positive.")

        if len(conv_channels) != 2:
            raise ValueError("Exactly two convolutional channel sizes are required.")

        if any(channels <= 0 for channels in conv_channels):
            raise ValueError("Convolutional channels must be positive.")

        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("Kernel size must be a positive odd number.")

        if pool_size <= 0:
            raise ValueError("Pool size must be positive.")

        if len(input_size) != 2 or any(size <= 0 for size in input_size):
            raise ValueError("Input dimensions must be positive.")

        if any(size < pool_size**2 for size in input_size):
            raise ValueError("Input dimensions must be at least pool_size squared.")

        if hidden_features <= 0:
            raise ValueError("Hidden features must be positive.")

        if num_classes <= 0:
            raise ValueError("Number of classes must be positive.")

        first_channels, second_channels = conv_channels

        self.features = nn.Sequential(
            nn.Conv2d(
                input_channels,
                first_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            activation(),
            nn.MaxPool2d(kernel_size=pool_size),
            nn.Conv2d(
                first_channels,
                second_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            activation(),
            nn.MaxPool2d(kernel_size=pool_size),
        )

        output_height = input_size[0] // pool_size**2
        output_width = input_size[1] // pool_size**2

        flattened_features = second_channels * output_height * output_width

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_features, hidden_features),
            activation(),
            nn.Linear(hidden_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
