
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = [
    "baseline_cnn_rgb",
    "baseline_cnn_all",
    "resnet18_rgb",
    "resnet18_rgb_nir",
    "resnet18_rgb_nir_swir",
    "resnet18_surface_bands",
    "resnet18_all",
    "resnet18_no_re_nir",
    "resnet18_no_swir",
    "resnet18_rgb_noise"
]

OUTPUT_DIR = ROOT / "models" / "release"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

total_original = 0
total_exported = 0

for experiment in EXPERIMENTS:

    source = ROOT / "models" / experiment / "best_model.pth"

    checkpoint = torch.load(
        source,
        map_location="cpu",
        weights_only=True
    )

    # Remove training states while retaining evaluation metadata.
    excluded_keys = {
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict"
    }

    lightweight = {
        key: value
        for key, value in checkpoint.items()
        if key not in excluded_keys
    }

    destination = OUTPUT_DIR / f"{experiment}.pth"

    torch.save(lightweight, destination)

    # Verify exported model weights.
    exported = torch.load(
        destination,
        map_location="cpu",
        weights_only=True
    )

    original_weights = checkpoint["model_state_dict"]
    exported_weights = exported["model_state_dict"]

    assert original_weights.keys() == exported_weights.keys()

    for key in original_weights:
        assert torch.equal(
            original_weights[key],
            exported_weights[key]
        ), f"Weight mismatch: {key}"

    original_size = source.stat().st_size / (1024 ** 2)
    exported_size = destination.stat().st_size / (1024 ** 2)

    total_original += original_size
    total_exported += exported_size

    print(
        f"{experiment:30s} "
        f"{original_size:8.2f} MB -> "
        f"{exported_size:8.2f} MB | Verified"
    )

print("\n" + "=" * 65)
print(f"Original total: {total_original:.2f} MB")
print(f"Exported total: {total_exported:.2f} MB")
print(
    f"Storage reduction: "
    f"{(1 - total_exported / total_original) * 100:.2f}%"
)
print("Saved to:", OUTPUT_DIR)
print("All exported model weights verified successfully.")
