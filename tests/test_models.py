import pytest
import torch
from torch import nn

from src.models.cnn import CNN
from src.models.fcn import FCN


@pytest.mark.parametrize(
    "model",
    [
        FCN(),
        CNN(activation=nn.ReLU),
        CNN(activation=nn.GELU),
    ],
)
def test_model_output_shape(model: nn.Module) -> None:
    images = torch.randn(8, 1, 28, 28)

    outputs = model(images)

    assert outputs.shape == (8, 10)
    assert outputs.dtype == torch.float32


@pytest.mark.parametrize(
    "model",
    [
        FCN(),
        CNN(activation=nn.ReLU),
        CNN(activation=nn.GELU),
    ],
)
def test_model_backward(model: nn.Module) -> None:
    images = torch.randn(8, 1, 28, 28)
    labels = torch.randint(0, 10, (8,))

    criterion = nn.CrossEntropyLoss()
    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()

    for parameter in model.parameters():
        if parameter.requires_grad:
            gradient = parameter.grad

            assert gradient is not None
            assert torch.isfinite(gradient).all()


def test_cnn_activation_variants_have_equal_parameter_counts() -> None:
    relu_model = CNN(activation=nn.ReLU)
    gelu_model = CNN(activation=nn.GELU)

    relu_parameters = sum(parameter.numel() for parameter in relu_model.parameters())
    gelu_parameters = sum(parameter.numel() for parameter in gelu_model.parameters())

    assert relu_parameters == gelu_parameters


def test_cnn_activation_variants_have_equal_architecture() -> None:
    relu_model = CNN(activation=nn.ReLU)
    gelu_model = CNN(activation=nn.GELU)

    relu_layers = [
        layer
        for layer in relu_model.modules()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    ]
    gelu_layers = [
        layer
        for layer in gelu_model.modules()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    ]

    assert len(relu_layers) == len(gelu_layers)

    for relu_layer, gelu_layer in zip(relu_layers, gelu_layers):
        assert type(relu_layer) is type(gelu_layer)
        assert relu_layer.weight.shape == gelu_layer.weight.shape


def test_fcn_rejects_invalid_input_features() -> None:
    with pytest.raises(ValueError):
        FCN(input_features=0)


def test_fcn_rejects_invalid_hidden_features() -> None:
    with pytest.raises(ValueError):
        FCN(hidden_features=(256, 0))


def test_cnn_rejects_invalid_kernel_size() -> None:
    with pytest.raises(ValueError):
        CNN(kernel_size=2)


def test_cnn_rejects_invalid_input_size() -> None:
    with pytest.raises(ValueError):
        CNN(input_size=(3, 28), pool_size=2)


def test_cnn_rejects_invalid_hidden_features() -> None:
    with pytest.raises(ValueError):
        CNN(hidden_features=0)
