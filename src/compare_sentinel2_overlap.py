
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]

SENTINEL_DIR = ROOT / "results" / "sentinel2"
OUTPUT_DIR = SENTINEL_DIR / "overlap_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


MODELS = {
    "RGB (3)": "resnet18_rgb",
    "RGB+NIR (4)": "resnet18_rgb_nir",
    "RGB+NIR+SWIR (6)": "resnet18_rgb_nir_swir",
    "Surface Bands (10)": "resnet18_surface_bands",
    "All Bands (13)": "resnet18_all",
}

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

CLASS_COLORS = [
    "#E8C547",
    "#176B32",
    "#8BC34A",
    "#808080",
    "#9C27B0",
    "#AED66B",
    "#E69535",
    "#D64545",
    "#2196F3",
    "#174E91",
]

STRIDE = 16


def read_raster(path):

    with rasterio.open(path) as src:

        array = src.read(1, masked=True)

        metadata = {
            "shape": array.shape,
            "transform": src.transform,
            "crs": src.crs,
        }

    return array, metadata


def verify_alignment(reference, current):

    if (
        reference["shape"] != current["shape"]
        or reference["crs"] != current["crs"]
        or not reference["transform"].almost_equals(
            current["transform"]
        )
    ):
        raise ValueError(
            "Prediction rasters are not spatially aligned."
        )


def load_prediction(run_dir):

    labels, label_meta = read_raster(
        run_dir / "land_cover_map.tif"
    )

    confidence, conf_meta = read_raster(
        run_dir / "confidence_map.tif"
    )

    verify_alignment(label_meta, conf_meta)

    label_data = labels.astype(np.float32).filled(np.nan)
    conf_data = confidence.astype(np.float32).filled(np.nan)

    valid = (
        np.isfinite(label_data)
        & (label_data >= 0)
        & (label_data < len(CLASS_NAMES))
        & (label_data == np.floor(label_data))
        & np.isfinite(conf_data)
        & (conf_data > 0)
        & (conf_data <= 1)
    )

    clean_labels = np.full(
        label_data.shape, -1, dtype=np.int16
    )

    clean_labels[valid] = label_data[valid].astype(np.int16)

    conf_data[~valid] = np.nan

    return clean_labels, conf_data, valid, label_meta


def save_figure(fig, filename):

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    print("\n--- Overlapping Sentinel-2 Model Comparison ---")

    maps = {}
    confidence_maps = {}
    valid_masks = {}
    distributions = {}
    confidence_rows = []
    stride_rows = []

    reference_meta = None

    # --------------------------------------------------
    # 1. Load all model predictions
    # --------------------------------------------------

    for name, run_name in MODELS.items():

        run_dir = SENTINEL_DIR / f"{run_name}_stride{STRIDE}"

        labels, confidence, valid, metadata = load_prediction(
            run_dir
        )

        if reference_meta is None:
            reference_meta = metadata
        else:
            verify_alignment(reference_meta, metadata)

        maps[name] = labels
        confidence_maps[name] = confidence
        valid_masks[name] = valid

        values = confidence[valid]

        if values.size == 0:
            raise ValueError(f"No valid predictions: {name}")

        distribution = pd.read_csv(
            run_dir / "class_distribution.csv"
        )

        distributions[name] = (
            distribution.set_index("class")["percentage"]
            .reindex(CLASS_NAMES)
            .fillna(0)
        )

        confidence_rows.append({
            "model": name,
            "valid_raster_cells": int(valid.sum()),
            "mean_confidence": float(values.mean()),
            "median_confidence": float(np.median(values)),
            "std_confidence": float(values.std()),
            "below_70_percentage": float(
                (values < 0.70).mean() * 100
            ),
        })

        # Compare original and overlapping inference
        # using each method's own valid prediction units.

        original_dir = SENTINEL_DIR / run_name

        old_labels, old_conf, old_valid, _ = load_prediction(
            original_dir
        )

        old_values = old_conf[old_valid]

        old_distribution = pd.read_csv(
            original_dir / "class_distribution.csv"
        )

        stride_rows.append({
            "model": name,
            "stride64_patches": int(
                old_distribution["patch_count"].sum()
            ),
            "stride16_cells": int(
                distribution["cell_count"].sum()
            ),
            "stride64_mean_confidence": float(
                old_values.mean()
            ),
            "stride16_mean_confidence": float(
                values.mean()
            ),
            "stride64_below_70_pct": float(
                (old_values < 0.70).mean() * 100
            ),
            "stride16_below_70_pct": float(
                (values < 0.70).mean() * 100
            ),
        })

        print(f"Loaded: {name}")

    names = list(MODELS.keys())

    common_valid = np.logical_and.reduce(
        [valid_masks[name] for name in names]
    )

    if not common_valid.any():
        raise ValueError("No common valid prediction cells.")

    print("\nRaster shape:", reference_meta["shape"])
    print("Common valid raster cells:", common_valid.sum())

    # --------------------------------------------------
    # 2. Combined land-cover maps
    # --------------------------------------------------

    cmap = ListedColormap(CLASS_COLORS)
    cmap.set_bad("#202020")

    norm = BoundaryNorm(
        np.arange(-0.5, 10.5, 1),
        cmap.N,
    )

    fig, axes = plt.subplots(
        2, 3, figsize=(21, 13)
    )

    for ax, name in zip(axes.flat, names):

        image = np.ma.masked_where(
            ~valid_masks[name],
            maps[name],
        )

        ax.imshow(
            image,
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )

        ax.set_title(name, fontsize=14)
        ax.axis("off")

    legend_handles = [
        Patch(color=color, label=name)
        for color, name in zip(
            CLASS_COLORS, CLASS_NAMES
        )
    ]

    legend_handles.append(
        Patch(color="#202020", label="No prediction")
    )

    axes.flat[-1].axis("off")

    axes.flat[-1].legend(
        handles=legend_handles,
        loc="center",
        fontsize=12,
        frameon=False,
    )

    fig.suptitle(
        "Ludhiana Land-Cover Mapping Across Spectral Configurations\n"
        "18 October 2026 | Overlapping Inference | Stride 16",
        fontsize=19,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    save_figure(
        fig, "combined_land_cover_maps.png"
    )

    # --------------------------------------------------
    # 3. Class distribution comparison
    # --------------------------------------------------

    distribution_df = pd.DataFrame(distributions)

    distribution_df.to_csv(
        OUTPUT_DIR / "class_distribution_comparison.csv"
    )

    fig, ax = plt.subplots(figsize=(13, 8))

    sns.heatmap(
        distribution_df,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={
            "label": "Predicted output cell percentage (%)"
        },
        ax=ax,
    )

    ax.set_title(
        "Land-Cover Distribution Across Spectral Configurations"
    )

    ax.set_xlabel("Spectral configuration")
    ax.set_ylabel("Land-cover class")

    plt.xticks(rotation=25, ha="right")

    save_figure(
        fig, "class_distribution_heatmap.png"
    )

    # --------------------------------------------------
    # 4. Pairwise spatial agreement
    # --------------------------------------------------

    agreement = pd.DataFrame(
        index=names,
        columns=names,
        dtype=float,
    )

    for name_a in names:

        for name_b in names:

            # Use the same spatial support for all pairs.
            agreement.loc[name_a, name_b] = (
                maps[name_a][common_valid]
                == maps[name_b][common_valid]
            ).mean() * 100

    agreement.to_csv(
        OUTPUT_DIR / "model_agreement.csv"
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    sns.heatmap(
        agreement,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        square=True,
        cbar_kws={
            "label": "Spatial prediction agreement (%)"
        },
        ax=ax,
    )

    ax.set_title(
        "Pairwise Agreement — Overlapping Inference"
    )

    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    save_figure(
        fig, "model_agreement_heatmap.png"
    )

    # --------------------------------------------------
    # 5. Confidence comparison
    # --------------------------------------------------

    confidence_df = pd.DataFrame(confidence_rows)

    confidence_df.to_csv(
        OUTPUT_DIR / "confidence_summary.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(names))
    width = 0.35

    ax.bar(
        x - width / 2,
        confidence_df["mean_confidence"] * 100,
        width,
        label="Mean confidence",
        color="#2878B5",
    )

    ax.bar(
        x + width / 2,
        confidence_df["median_confidence"] * 100,
        width,
        label="Median confidence",
        color="#E69535",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")

    ax.set_ylabel("Confidence (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Overlapping Prediction Confidence")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig, "confidence_comparison.png"
    )

    # --------------------------------------------------
    # 6. Spatial disagreement map
    # --------------------------------------------------

    stacked = np.stack(
        [maps[name] for name in names]
    )

    votes = np.stack([
        (stacked == class_id).sum(axis=0)
        for class_id in range(len(CLASS_NAMES))
    ])

    maximum_votes = votes.max(axis=0)

    disagreement = (
        len(names) - maximum_votes
    ).astype(np.float32)

    disagreement[~common_valid] = np.nan

    disagreement_cmap = ListedColormap([
        "#238B45",
        "#A6D96A",
        "#FEE08B",
        "#D73027",
        "#762A83",
    ])

    disagreement_cmap.set_bad("#202020")

    disagreement_norm = BoundaryNorm(
        np.arange(-0.5, 5.5, 1),
        disagreement_cmap.N,
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    image = ax.imshow(
        disagreement,
        cmap=disagreement_cmap,
        norm=disagreement_norm,
        interpolation="nearest",
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=[0, 1, 2, 3, 4],
        shrink=0.8,
    )

    colorbar.set_label(
        "Models not supporting the most-voted class"
    )

    ax.set_title(
        "Spatial Model Disagreement — Ludhiana"
    )

    ax.axis("off")

    save_figure(
        fig, "spatial_disagreement_map.png"
    )

    disagreement_rows = []

    for level in range(5):

        count = int(
            (disagreement[common_valid] == level).sum()
        )

        disagreement_rows.append({
            "disagreement_level": level,
            "maximum_models_agreeing": 5 - level,
            "raster_cell_count": count,
            "percentage": (
                count / common_valid.sum() * 100
            ),
        })

    disagreement_df = pd.DataFrame(
        disagreement_rows
    )

    disagreement_df.to_csv(
        OUTPUT_DIR / "disagreement_summary.csv",
        index=False,
    )

    # Save georeferenced disagreement raster.

    with rasterio.open(
        OUTPUT_DIR / "spatial_disagreement_map.tif",
        "w",
        driver="GTiff",
        height=disagreement.shape[0],
        width=disagreement.shape[1],
        count=1,
        dtype="uint8",
        crs=reference_meta["crs"],
        transform=reference_meta["transform"],
        nodata=255,
        compress="lzw",
    ) as dst:

        output = np.where(
            common_valid,
            disagreement,
            255,
        ).astype(np.uint8)

        dst.write(output, 1)

    # --------------------------------------------------
    # 7. Stride 64 vs stride 16
    # --------------------------------------------------

    stride_df = pd.DataFrame(stride_rows)

    stride_df.to_csv(
        OUTPUT_DIR / "stride_comparison.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        x - width / 2,
        stride_df["stride64_mean_confidence"] * 100,
        width,
        label="Stride 64",
        color="#7F8C8D",
    )

    ax.bar(
        x + width / 2,
        stride_df["stride16_mean_confidence"] * 100,
        width,
        label="Stride 16",
        color="#2878B5",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")

    ax.set_ylabel("Mean confidence (%)")
    ax.set_ylim(0, 100)

    ax.set_title(
        "Non-Overlapping vs Overlapping Prediction Confidence"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig, "stride_confidence_comparison.png"
    )

    # --------------------------------------------------
    # 8. Final summary
    # --------------------------------------------------

    print("\n--- Confidence Summary ---")

    print(
        confidence_df.round(4).to_string(index=False)
    )

    print("\n--- Pairwise Model Agreement (%) ---")

    print(agreement.round(2).to_string())

    print("\n--- Spatial Disagreement Summary ---")

    print(
        disagreement_df.round(4).to_string(index=False)
    )

    print("\n--- Stride Comparison ---")

    print(
        stride_df.round(4).to_string(index=False)
    )

    print("\n--- Comparison Completed ---")

    print("Results saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
