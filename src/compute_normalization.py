from pathlib import Path
import json

import numpy as np
import pandas as pd
import rasterio

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "dataset" / "splits"

OUTPUT_PATH = ROOT / "dataset" / "normalization"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

NUM_CHANNELS = 13

# Load only training images
train_df = pd.read_csv(SPLIT_PATH / "train.csv")

print("Training images:", len(train_df))

channel_sum = np.zeros(NUM_CHANNELS, dtype=np.float64)

channel_squared_sum = np.zeros(
    NUM_CHANNELS, dtype=np.float64
)

total_pixels = 0


for relative_path in tqdm(
    train_df["image_path"],
    desc="Computing normalization"
):

    image_path = ROOT / relative_path

    with rasterio.open(image_path) as src:
        image = src.read().astype(np.float64)

    assert image.shape == (13, 64, 64), (
        f"Unexpected image shape: {image_path}"
    )

    assert np.isfinite(image).all(), (
        f"Invalid pixel values: {image_path}"
    )

    # Sum of pixel values per channel
    channel_sum += image.sum(axis=(1, 2))

    # Sum of squared pixel values per channel
    channel_squared_sum += (
        image ** 2
    ).sum(axis=(1, 2))

    total_pixels += image.shape[1] * image.shape[2]


# Calculate channel-wise mean
mean = channel_sum / total_pixels

# Calculate channel-wise variance
variance = (
    channel_squared_sum / total_pixels
) - mean ** 2

# Prevent small negative values from rounding
variance = np.maximum(variance, 0)

std = np.sqrt(variance)

assert np.all(std > 0), "Zero variance channel detected"


print("\n--- Channel-wise Normalization ---")

for i in range(NUM_CHANNELS):

    print(
        f"Channel {i + 1:02d} | "
        f"Mean: {mean[i]:10.4f} | "
        f"Std: {std[i]:10.4f}"
    )


statistics = {
    "num_channels": NUM_CHANNELS,
    "num_images": len(train_df),
    "pixels_per_channel": total_pixels,
    "mean": mean.tolist(),
    "std": std.tolist()
}


with open(
    OUTPUT_PATH / "normalization.json",
    "w"
) as f:

    json.dump(statistics, f, indent=4)


print("\nTotal pixels per channel:", total_pixels)

print("\nNormalization statistics saved to:")

print(OUTPUT_PATH / "normalization.json")