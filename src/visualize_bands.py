from pathlib import Path
import rasterio
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "dataset" / "EuroSAT_MS"
RESULTS_PATH = ROOT / "results" / "eda"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

# Select a sample image
sample_path = DATASET_PATH / "AnnualCrop" / "AnnualCrop_1.tif"

with rasterio.open(sample_path) as src:
    image = src.read().astype(np.float32)

    print("Image shape:", image.shape)
    print("Band descriptions:", src.descriptions)

# Expected EuroSAT channel ordering
band_names = [
    "B01 - Coastal Aerosol",
    "B02 - Blue",
    "B03 - Green",
    "B04 - Red",
    "B05 - Red Edge 1",
    "B06 - Red Edge 2",
    "B07 - Red Edge 3",
    "B08 - NIR",
    "B09 - Water Vapour",
    "B10 - Cirrus",
    "B11 - SWIR 1",
    "B12 - SWIR 2",
    "B8A - Narrow NIR"
]


def normalize(band):
    low = np.percentile(band, 2)
    high = np.percentile(band, 98)

    return np.clip(
        (band - low) / (high - low + 1e-8),
        0, 1
    )


fig, axes = plt.subplots(3, 5, figsize=(18, 11))

axes = axes.flatten()

# Display individual spectral bands
for i in range(13):
    axes[i].imshow(
        normalize(image[i]),
        cmap="gray"
    )

    axes[i].set_title(band_names[i])
    axes[i].axis("off")

# RGB composite
rgb = image[[3, 2, 1]].transpose(1, 2, 0)

axes[13].imshow(normalize(rgb))
axes[13].set_title("True Colour (RGB)")
axes[13].axis("off")

# False-colour composite
false_color = image[[7, 3, 2]].transpose(1, 2, 0)

axes[14].imshow(normalize(false_color))
axes[14].set_title("False Colour (NIR)")
axes[14].axis("off")

fig.suptitle(
    f"EuroSAT Spectral Analysis - {sample_path.name}",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "spectral_bands.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()