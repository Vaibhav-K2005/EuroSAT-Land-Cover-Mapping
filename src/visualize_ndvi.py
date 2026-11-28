from pathlib import Path
import rasterio
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "dataset" / "EuroSAT_MS"
RESULTS_PATH = ROOT / "results" / "eda"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

fig, axes = plt.subplots(
    2, 5,
    figsize=(18, 8),
    constrained_layout=True
)

print("--- NDVI Analysis ---\n")

for ax, folder in zip(axes.flatten(), classes):

    sample_path = sorted(folder.glob("*.tif"))[0]

    with rasterio.open(sample_path) as src:
        image = src.read().astype(np.float32)

    red = image[3]
    nir = image[7]

    # Calculate pixel-wise NDVI
    ndvi = (nir - red) / (nir + red + 1e-8)

    ndvi = np.clip(ndvi, -1, 1)

    mean_ndvi = ndvi.mean()

    print(
        f"{folder.name:25s} | "
        f"Mean: {mean_ndvi:.4f} | "
        f"Min: {ndvi.min():.4f} | "
        f"Max: {ndvi.max():.4f}"
    )

    plot = ax.imshow(
        ndvi,
        cmap="RdYlGn",
        vmin=-1,
        vmax=1
    )

    ax.set_title(
        f"{folder.name}\n"
        f"Mean NDVI: {mean_ndvi:.3f}"
    )

    ax.axis("off")

fig.colorbar(
    plot,
    ax=axes,
    shrink=0.8,
    label="NDVI"
)

fig.suptitle(
    "EuroSAT - Vegetation Index Analysis",
    fontsize=18
)

plt.savefig(
    RESULTS_PATH / "ndvi_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()