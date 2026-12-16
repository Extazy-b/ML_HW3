import torch
from torch import nn


class FCN(nn.Module):
    """Fully Connected Network."""

    def __init__(
        self,
        input_features: int = 784,
        hidden_features: tuple[int, ...] = (256, 128),
        num_classes: int = 10,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        """
        Initialize the fully connected network.

        Args:
            input_features: Number of input features.
            hidden_features: Number of neurons in each hidden layer.
            num_classes: Number of output classes.
            activation: Activation function used between linear layers.
        """
        super().__init__()

        if input_features <= 0:
            raise ValueError("Input features must be positive.")

        if any(features <= 0 for features in hidden_features):
            raise ValueError("Hidden features must be positive.")

        if num_classes <= 0:
            raise ValueError("Number of classes must be positive.")

        layers: list[nn.Module] = [nn.Flatten()]

        previous_features = input_features

        for features in hidden_features:
            layers.extend(
                [
                    nn.Linear(previous_features, features),
                    activation(),
                ]
            )
            previous_features = features

        layers.append(nn.Linear(previous_features, num_classes))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
