import torch

from dataset import EuroSATDataset, get_dataloaders


def main():

    print("--- Dataset Verification ---")

    configurations = [
        "rgb",
        "rgb_nir",
        "rgb_nir_swir",
        "surface_bands",
        "all"
    ]

    for config in configurations:

        dataset = EuroSATDataset(
            split="train",
            bands=config
        )

        image, label = dataset[0]

        print(
            f"{config:20s} | "
            f"Shape: {str(tuple(image.shape)):15s} | "
            f"Label: {label}"
        )

    print("\n--- DataLoader Verification ---")

    train_loader, val_loader, test_loader = (
        get_dataloaders(
            bands="all",
            batch_size=64,
            num_workers=4
        )
    )

    images, labels = next(iter(train_loader))

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    print("\nBatch shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("Batch mean:", images.mean().item())
    print("Batch std:", images.std().item())

    assert torch.isfinite(images).all()

    print("\n--- GPU Verification ---")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    images = images.to(device)
    labels = labels.to(device)

    print("Device:", device)
    print("Image device:", images.device)
    print("Label device:", labels.device)

    if torch.cuda.is_available():

        print(
            "GPU memory allocated:",
            round(
                torch.cuda.memory_allocated()
                / 1024**2,
                2
            ),
            "MB"
        )

    print("\nData pipeline verification successful.")


if __name__ == "__main__":
    main()