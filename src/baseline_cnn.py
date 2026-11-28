import torch
import torch.nn as nn


class BaselineCNN(nn.Module):

    def __init__(
        self,
        in_channels=13,
        num_classes=10
    ):

        super().__init__()

        self.features = nn.Sequential(

            self.conv_block(in_channels, 32),

            self.conv_block(32, 64),

            self.conv_block(64, 128),

            self.conv_block(128, 256)

        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, num_classes)

        )

    @staticmethod
    def conv_block(in_channels, out_channels):

        return nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2)

        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = BaselineCNN(
        in_channels=13,
        num_classes=10
    ).to(device)

    print(model)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    x = torch.randn(
        64, 13, 64, 64
    ).to(device)

    output = model(x)

    print("\nInput shape:", x.shape)
    print("Output shape:", output.shape)
    print("Device:", output.device)

    assert output.shape == (64, 10)

    print("\nModel verification successful.")