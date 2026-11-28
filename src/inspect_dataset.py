from pathlib import Path
import rasterio
import numpy as np

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "dataset"
    / "EuroSAT_MS"
)

classes = sorted([
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

print("Number of classes:", len(classes))

total_images = 0

print("\n--- Class Distribution ---")

for folder in classes:
    images = list(folder.glob("*.tif"))
    total_images += len(images)

    print(f"{folder.name:25s}: {len(images)}")

print("\nTotal images:", total_images)

# Read a sample multispectral image
sample_path = next(DATASET_PATH.rglob("*.tif"))

with rasterio.open(sample_path) as src:
    image = src.read()

    print("\n--- Sample Image Information ---")
    print("File:", sample_path.name)
    print("Shape:", image.shape)
    print("Data type:", image.dtype)
    print("Number of bands:", src.count)
    print("Height:", src.height)
    print("Width:", src.width)

print("\n--- Pixel Statistics ---")
print("Minimum:", image.min())
print("Maximum:", image.max())
print("Mean:", image.mean())
print("Standard deviation:", image.std())

print("\n--- Individual Band Statistics ---")

for i, band in enumerate(image):
    print(
        f"Band {i + 1:02d} | "
        f"Min: {band.min():6.0f} | "
        f"Max: {band.max():6.0f} | "
        f"Mean: {band.mean():8.2f} | "
        f"Std: {band.std():8.2f}"
    )