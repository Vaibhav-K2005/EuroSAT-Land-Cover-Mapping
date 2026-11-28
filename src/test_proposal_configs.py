import torch

from dataset import (
    EuroSATDataset,
    BAND_CONFIGS,
    get_input_channels
)

from model_factory import build_model


def main():

    expected_channels = {
        "rgb": 3,
        "rgb_nir": 4,
        "rgb_nir_swir": 6,
        "surface_bands": 10,
        "all": 13,
        "no_re_nir": 8,
        "no_swir": 11,
        "rgb_noise": 13
    }

    print("\n--- Testing All Configurations ---\n")

    for bands, channels in expected_channels.items():

        dataset = EuroSATDataset(
            split="val",
            bands=bands,
            augment=False
        )

        image, label = dataset[0]

        assert image.shape == (channels, 64, 64)
        assert get_input_channels(bands) == channels
        assert torch.isfinite(image).all()
        assert 0 <= label < 10

        print(
            f"PASS: {bands:20s} "
            f"Shape: {tuple(image.shape)}"
        )

    print("\n--- Testing Noise Generation ---\n")

    train_dataset = EuroSATDataset(
        split="train",
        bands="rgb_noise",
        augment=False
    )

    val_dataset = EuroSATDataset(
        split="val",
        bands="rgb_noise",
        augment=False
    )

    test_dataset = EuroSATDataset(
        split="test",
        bands="rgb_noise",
        augment=False
    )

    train_a, _ = train_dataset[0]
    train_b, _ = train_dataset[0]

    assert not torch.equal(
        train_a[3:], train_b[3:]
    )

    print("PASS: Training noise changes on every access")

    val_a, _ = val_dataset[0]
    val_b, _ = val_dataset[0]

    assert torch.equal(val_a, val_b)

    print("PASS: Validation noise is deterministic")

    test_a, _ = test_dataset[0]
    test_b, _ = test_dataset[0]

    assert torch.equal(test_a, test_b)

    print("PASS: Test noise is deterministic")

    assert not torch.equal(
        val_a[3:], test_a[3:]
    )

    print("PASS: Validation and test noise are different")

    rgb_dataset = EuroSATDataset(
        split="val",
        bands="rgb",
        augment=False
    )

    rgb_image, _ = rgb_dataset[0]

    assert torch.equal(
        rgb_image, val_a[:3]
    )

    print("PASS: Original RGB values are preserved")

    noise = val_a[3:]

    mean = noise.mean().item()
    std = noise.std().item()

    print(f"\nNoise mean: {mean:.6f}")
    print(f"Noise std:  {std:.6f}")

    assert abs(mean) < 0.05
    assert abs(std - 1.0) < 0.05

    print("PASS: Noise mean and standard deviation")

    print("\n--- Testing Model Compatibility ---\n")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    for bands in [
        "no_re_nir",
        "no_swir",
        "rgb_noise"
    ]:

        channels = get_input_channels(bands)

        model = build_model(
            architecture="resnet18",
            in_channels=channels,
            num_classes=10
        ).to(device)

        model.eval()

        dataset = EuroSATDataset(
            split="val",
            bands=bands,
            augment=False
        )

        image, _ = dataset[0]

        dummy = image.unsqueeze(0).to(device)

        with torch.inference_mode():
            output = model(dummy)

        assert output.shape == (1, 10)
        assert torch.isfinite(output).all()

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(
            f"PASS: {bands:15s} | "
            f"Output: {tuple(output.shape)} | "
            f"Parameters: {parameters:,}"
        )

        del model

    print("\nALL TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()