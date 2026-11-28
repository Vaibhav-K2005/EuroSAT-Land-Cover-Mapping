from pathlib import Path

import argparse
import json
import numpy as np
import pandas as pd
import rasterio
import torch
import matplotlib.pyplot as plt

from affine import Affine
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from model_factory import build_model
from dataset import BAND_CONFIGS


ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    ROOT / "dataset" / "sentinel2" / "processed"
    / "ludhiana_multispectral.tif"
)

PATCH_SIZE = 64
BATCH_SIZE = 64

CLASS_COLORS = [
    "#E6C84F",  # AnnualCrop
    "#176B32",  # Forest
    "#8BC34A",  # HerbaceousVegetation
    "#808080",  # Highway
    "#9C27B0",  # Industrial
    "#B5D66D",  # Pasture
    "#E69535",  # PermanentCrop
    "#D64545",  # Residential
    "#2196F3",  # River
    "#124C91"   # SeaLake
]

NODATA = 255


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        default="resnet18_rgb_nir_swir"
    )

    args = parser.parse_args()

    output_dir = (
        ROOT / "results" / "sentinel2"
        / args.run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\n--- Sentinel-2 Land-Cover Prediction ---")
    print("Device:", device)
    print("Model:", args.run_name)

    # Load trained checkpoint

    checkpoint_path = (
        ROOT / "models" / args.run_name
        / "best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    band_indices = checkpoint["band_indices"]

    assert band_indices == BAND_CONFIGS[
        checkpoint["bands"]
    ]

    model = build_model(
        architecture=checkpoint["architecture"],
        in_channels=checkpoint["in_channels"],
        num_classes=checkpoint["num_classes"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # Load class mapping

    with open(
        ROOT / "dataset" / "splits"
        / "class_mapping.json"
    ) as file:

        mapping = json.load(file)

    class_names = [
        name for name, label in sorted(
            mapping.items(),
            key=lambda item: item[1]
        )
    ]

    # Load training normalization statistics

    with open(
        ROOT / "dataset" / "normalization"
        / "normalization.json"
    ) as file:

        stats = json.load(file)

    mean = np.array(
        stats["mean"],
        dtype=np.float32
    )[band_indices].reshape(-1, 1, 1)

    std = np.array(
        stats["std"],
        dtype=np.float32
    )[band_indices].reshape(-1, 1, 1)

    # Read processed satellite image

    with rasterio.open(IMAGE_PATH) as src:

        stack = src.read().astype(np.float32)

        valid = src.dataset_mask() > 0

        transform = src.transform
        crs = src.crs

        height = src.height
        width = src.width

    print("Image shape:", stack.shape)
    print("Selected bands:", checkpoint["bands"])

    rows = height // PATCH_SIZE
    cols = width // PATCH_SIZE

    print("Patch grid:", rows, "x", cols)
    print("Potential patches:", rows * cols)

    class_grid = np.full(
        (rows, cols),
        NODATA,
        dtype=np.uint8
    )

    confidence_grid = np.full(
        (rows, cols),
        np.nan,
        dtype=np.float32
    )

    patches = []
    locations = []
    records = []

    # Extract non-overlapping patches

    for row in range(rows):

        for col in range(cols):

            y = row * PATCH_SIZE
            x = col * PATCH_SIZE

            patch_mask = valid[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            # Reject patches with invalid pixels

            if not patch_mask.all():
                continue

            patch = stack[
                band_indices,
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            # Apply EuroSAT training normalization

            patch = (patch - mean) / std

            patches.append(patch)
            locations.append((row, col))

    print("Valid patches:", len(patches))
    print(
        "Rejected patches:",
        rows * cols - len(patches)
    )

    if not patches:
        raise ValueError("No valid patches found.")

    # GPU batch inference

    print("\nRunning model inference...")

    with torch.inference_mode():

        for start in range(
            0, len(patches), BATCH_SIZE
        ):

            batch = np.stack(
                patches[start:start + BATCH_SIZE]
            )

            inputs = torch.from_numpy(
                batch
            ).to(device)

            logits = model(inputs)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, predictions = (
                probabilities.max(dim=1)
            )

            predictions = predictions.cpu().numpy()
            confidence = confidence.cpu().numpy()

            for index, prediction in enumerate(
                predictions
            ):

                row, col = locations[start + index]

                score = float(confidence[index])

                class_grid[row, col] = prediction
                confidence_grid[row, col] = score

                center_x, center_y = transform * (
                    col * PATCH_SIZE + PATCH_SIZE / 2,
                    row * PATCH_SIZE + PATCH_SIZE / 2
                )

                records.append({
                    "patch_row": row,
                    "patch_col": col,
                    "center_easting": center_x,
                    "center_northing": center_y,
                    "predicted_label": int(prediction),
                    "predicted_class":
                        class_names[prediction],
                    "confidence": score
                })

    # Save patch predictions

    df = pd.DataFrame(records)

    df.to_csv(
        output_dir / "patch_predictions.csv",
        index=False
    )

    # Save geographically referenced prediction map

    patch_transform = transform * Affine.scale(
        PATCH_SIZE,
        PATCH_SIZE
    )

    with rasterio.open(
        output_dir / "land_cover_map.tif",
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=patch_transform,
        nodata=NODATA
    ) as dst:

        dst.write(class_grid, 1)

    # Save confidence GeoTIFF

    with rasterio.open(
        output_dir / "confidence_map.tif",
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype="float32",
        crs=crs,
        transform=patch_transform,
        nodata=-9999.0
    ) as dst:

        dst.write(
            np.nan_to_num(
                confidence_grid,
                nan=-9999.0
            ),
            1
        )

    # Prepare RGB visualization

    rgb = stack[[3, 2, 1]].copy()

    for channel in range(3):

        low, high = np.percentile(
            rgb[channel][valid],
            [2, 98]
        )

        rgb[channel] = np.clip(
            (rgb[channel] - low)
            / max(high - low, 1e-6),
            0,
            1
        )

    rgb[:, ~valid] = 0

    rgb = np.moveaxis(rgb, 0, -1)

    # Crop RGB to complete patch extent

    rgb = rgb[
        :rows * PATCH_SIZE,
        :cols * PATCH_SIZE
    ]

    # Expand patch map for visualization

    expanded_map = np.repeat(
        np.repeat(
            class_grid,
            PATCH_SIZE,
            axis=0
        ),
        PATCH_SIZE,
        axis=1
    )

    masked_map = np.ma.masked_equal(
        expanded_map,
        NODATA
    )

    cmap = ListedColormap(CLASS_COLORS)
    cmap.set_bad(color="#222222")

    norm = BoundaryNorm(
        np.arange(-0.5, 10.5, 1),
        cmap.N
    )

    legend = [
        Patch(
            facecolor=CLASS_COLORS[index],
            label=name
        )
        for index, name in enumerate(class_names)
    ]

    legend.append(
        Patch(
            facecolor="#222222",
            label="No prediction"
        )
    )

    # Generate side-by-side map

    fig, axes = plt.subplots(
        1, 3,
        figsize=(21, 8)
    )

    axes[0].imshow(rgb)
    axes[0].set_title("Original Sentinel-2 RGB")

    axes[1].imshow(
        masked_map,
        cmap=cmap,
        norm=norm,
        interpolation="nearest"
    )

    axes[1].set_title("Predicted Land Cover")

    axes[2].imshow(rgb)

    axes[2].imshow(
        masked_map,
        cmap=cmap,
        norm=norm,
        alpha=0.45,
        interpolation="nearest"
    )

    axes[2].set_title("Land-Cover Overlay")

    for ax in axes:
        ax.axis("off")

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=6
    )

    fig.suptitle(
        "Ludhiana Land-Cover Mapping\n"
        f"18 October 2026 | {args.run_name}",
        fontsize=16
    )

    plt.tight_layout(
        rect=[0, 0.12, 1, 0.93]
    )

    plt.savefig(
        output_dir / "land_cover_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # Confidence visualization

    plt.figure(figsize=(12, 9))

    plt.imshow(
        confidence_grid,
        cmap="viridis",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    plt.colorbar(label="Softmax confidence")

    plt.title("Ludhiana Prediction Confidence")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        output_dir / "confidence_map.png",
        dpi=200
    )

    plt.close()

    # Class distribution

    counts = df["predicted_class"].value_counts()

    summary = pd.DataFrame({
        "class": class_names,
        "patch_count": [
            int(counts.get(name, 0))
            for name in class_names
        ]
    })

    summary["percentage"] = (
        summary["patch_count"] / len(df) * 100
    )

    patch_area = abs(
        transform.a * transform.e
        - transform.b * transform.d
    ) * PATCH_SIZE ** 2 / 1e6

    summary["predicted_area_km2"] = (
        summary["patch_count"] * patch_area
    )

    summary.to_csv(
        output_dir / "class_distribution.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    plt.barh(
        class_names,
        summary["percentage"],
        color=CLASS_COLORS
    )

    plt.xlabel("Percentage of classified patches")
    plt.title("Predicted Land-Cover Distribution")
    plt.tight_layout()

    plt.savefig(
        output_dir / "class_distribution.png",
        dpi=200
    )

    plt.close()

    print("\n--- Predicted Class Distribution ---")

    print(summary.to_string(index=False))

    print("\n--- Confidence Statistics ---")

    print(
        "Mean confidence:",
        f"{df['confidence'].mean():.4f}"
    )

    print(
        "Median confidence:",
        f"{df['confidence'].median():.4f}"
    )

    print(
        "Patches below 70% confidence:",
        int((df["confidence"] < 0.70).sum())
    )

    print("\nPrediction completed successfully.")

    print("Results saved at:", output_dir)


if __name__ == "__main__":
    main()