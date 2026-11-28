from pathlib import Path
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import random

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "dataset"
    / "EuroSAT_MS"
)

RESULTS_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "eda"
)

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

random.seed(42)

classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])


def normalize_rgb(rgb):
    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    rgb = (rgb - low) / (high - low + 1e-8)

    return np.clip(rgb, 0, 1)


fig, axes = plt.subplots(2, 5, figsize=(16, 7))

for ax, folder in zip(axes.flatten(), classes):

    images = sorted(folder.glob("*.tif"))
    sample = random.choice(images)

    with rasterio.open(sample) as src:
        image = src.read().astype(np.float32)

    # Red, Green, Blue
    rgb = image[[3, 2, 1]]

    # Convert CHW to HWC
    rgb = np.transpose(rgb, (1, 2, 0))

    rgb = normalize_rgb(rgb)

    ax.imshow(rgb)
    ax.set_title(folder.name, fontsize=11)
    ax.axis("off")

fig.suptitle(
    "EuroSAT - Land Cover Classes",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "class_samples.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()