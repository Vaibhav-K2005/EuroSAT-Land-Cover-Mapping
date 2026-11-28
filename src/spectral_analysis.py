from pathlib import Path
import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "dataset" / "EuroSAT_MS"
RESULTS_PATH = ROOT / "results" / "eda"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

band_names = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B09", "B10", "B11", "B12", "B8A"
]

# Arrange bands in spectral wavelength order
band_order = [
    0, 1, 2, 3, 4, 5, 6,
    7, 12, 8, 9, 10, 11
]

ordered_names = [
    band_names[i] for i in band_order
]

spectral_signatures = {}
ndvi_statistics = []

for folder in classes:

    images = sorted(folder.glob("*.tif"))

    band_means = []
    ndvi_means = []

    for path in tqdm(images, desc=folder.name):

        with rasterio.open(path) as src:
            image = src.read().astype(np.float32)

        # Average intensity of each spectral band
        means = image.mean(axis=(1, 2))

        band_means.append(means)

        # Calculate NDVI
        red = image[3]
        nir = image[7]

        ndvi = (nir - red) / (nir + red + 1e-8)

        ndvi_means.append(ndvi.mean())

    band_means = np.array(band_means)
    ndvi_means = np.array(ndvi_means)

    spectral_signatures[folder.name] = (
        band_means.mean(axis=0)
    )

    ndvi_statistics.append({
        "Class": folder.name,
        "Images": len(images),
        "Mean_NDVI": ndvi_means.mean(),
        "Std_NDVI": ndvi_means.std(),
        "Min_NDVI": ndvi_means.min(),
        "Max_NDVI": ndvi_means.max()
    })


# Save spectral statistics
spectral_df = pd.DataFrame.from_dict(
    spectral_signatures,
    orient="index",
    columns=band_names
)

spectral_df.to_csv(
    RESULTS_PATH / "spectral_signatures.csv"
)


# Save NDVI statistics
ndvi_df = pd.DataFrame(ndvi_statistics)

ndvi_df.to_csv(
    RESULTS_PATH / "ndvi_statistics.csv",
    index=False
)

print("\n--- Class-wise NDVI Statistics ---")
print(ndvi_df.to_string(index=False))


# Plot spectral signatures
plt.figure(figsize=(15, 8))

for class_name, signature in spectral_signatures.items():

    plt.plot(
        ordered_names,
        signature[band_order],
        marker="o",
        linewidth=2,
        label=class_name
    )

plt.title("EuroSAT - Class-wise Spectral Signatures")
plt.xlabel("Sentinel-2 Spectral Band")
plt.ylabel("Mean Raw Pixel Intensity")

plt.legend(bbox_to_anchor=(1.02, 1))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "spectral_signatures.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Plot class-wise NDVI with standard deviation
plt.figure(figsize=(14, 7))

plt.bar(
    ndvi_df["Class"],
    ndvi_df["Mean_NDVI"],
    yerr=ndvi_df["Std_NDVI"],
    capsize=5
)

plt.axhline(0, color="black", linewidth=1)

plt.title("Class-wise NDVI Distribution")
plt.ylabel("Mean NDVI")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "class_ndvi_statistics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()