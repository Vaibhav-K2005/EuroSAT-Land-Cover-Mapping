from baseline_cnn import BaselineCNN
from resnet_model import build_resnet18


ARCHITECTURES = [
    "baseline_cnn",
    "resnet18"
]


def build_model(
    architecture="baseline_cnn",
    in_channels=13,
    num_classes=10
):

    if architecture == "baseline_cnn":

        return BaselineCNN(
            in_channels=in_channels,
            num_classes=num_classes
        )

    elif architecture == "resnet18":

        return build_resnet18(
            in_channels=in_channels,
            num_classes=num_classes
        )

    else:

        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )