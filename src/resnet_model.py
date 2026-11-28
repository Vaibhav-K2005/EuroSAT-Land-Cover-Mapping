import torch
import torch.nn as nn

from torchvision.models import resnet18


def build_resnet18(
    in_channels=13,
    num_classes=10
):

    model = resnet18(weights=None)

    # Support multispectral input
    model.conv1 = nn.Conv2d(
        in_channels=in_channels,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    # Remove initial max pooling
    model.maxpool = nn.Identity()

    # Replace classification head
    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    # Initialize the modified convolution
    nn.init.kaiming_normal_(
        model.conv1.weight,
        mode="fan_out",
        nonlinearity="relu"
    )

    return model


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    for channels in [3, 4, 6, 10, 13]:

        model = build_resnet18(
            in_channels=channels,
            num_classes=10
        ).to(device)

        model.eval()

        parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        x = torch.randn(
            8, channels, 64, 64
        ).to(device)

        with torch.inference_mode():

            output = model(x)

        assert output.shape == (8, 10)

        print(
            f"Channels: {channels:2d} | "
            f"Parameters: {parameters:,} | "
            f"Output: {tuple(output.shape)}"
        )

        del model, x, output

    print("\nDevice:", device)
    print("ResNet18 verification successful.")