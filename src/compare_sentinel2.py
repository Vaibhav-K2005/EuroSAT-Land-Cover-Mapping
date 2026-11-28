
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
import rasterio


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "sentinel2"
OUTPUT_DIR = RESULTS_DIR / "comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


EXPERIMENTS = {
    "resnet18_rgb": "RGB (3)",
    "resnet18_rgb_nir": "RGB+NIR (4)",
    "resnet18_rgb_nir_swir": "RGB+NIR+SWIR (6)",
    "resnet18_surface_bands": "Surface Bands (10)",
    "resnet18_all": "All Bands (13)",
}

CLASSES = [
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

COLORS = [
    "#E6C84F",
    "#176B32",
    "#8BC34A",
    "#808080",
    "#9C27B0",
    "#B5D66D",
    "#E69535",
    "#D64545",
    "#2196F3",
    "#124C91",
]

sns.set_theme(style="whitegrid")


def load_results():

    distributions = {}
    predictions = {}
    summary = []

    for run_name, label in EXPERIMENTS.items():

        folder = RESULTS_DIR / run_name

        distribution = pd.read_csv(
            folder / "class_distribution.csv"
        )

        patches = pd.read_csv(
            folder / "patch_predictions.csv"
        )

        distributions[label] = distribution

        confidence_column = next(
            (
                col for col in patches.columns
                if col.lower() in [
                    "confidence",
                    "prediction_confidence",
                    "softmax_confidence",
                ]
            ),
            None,
        )

        if confidence_column is None:
            raise ValueError(
                f"Confidence column not found in {run_name}. "
                f"Columns: {patches.columns.tolist()}"
            )

        confidence = pd.to_numeric(
            patches[confidence_column],
            errors="coerce",
        ).dropna().to_numpy()

        with rasterio.open(
            folder / "land_cover_map.tif"
        ) as src:

            predictions[label] = {
                "map": src.read(1),
                "transform": src.transform,
                "crs": src.crs,
            }

        summary.append({
            "model": label,
            "valid_patches": len(confidence),
            "mean_confidence": confidence.mean(),
            "median_confidence": np.median(confidence),
            "std_confidence": confidence.std(),
            "below_70_percent": int(
                (confidence < 0.7).sum()
            ),
            "below_70_percentage": (
                (confidence < 0.7).mean() * 100
            ),
        })

        print(f"Loaded: {label}")

    return (
        distributions,
        predictions,
        pd.DataFrame(summary),
    )


def plot_map_comparison():

    fig, axes = plt.subplots(
        5, 1,
        figsize=(20, 30),
    )

    for ax, (run_name, label) in zip(
        axes, EXPERIMENTS.items()
    ):

        image_path = (
            RESULTS_DIR
            / run_name
            / "land_cover_comparison.png"
        )

        image = mpimg.imread(image_path)

        ax.imshow(image)
        ax.axis("off")

    fig.suptitle(
        "Ludhiana Land-Cover Mapping\n"
        "Comparison of Five Spectral Configurations",
        fontsize=24,
        fontweight="bold",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    plt.savefig(
        OUTPUT_DIR / "all_model_maps.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


def plot_class_distribution(distributions):

    table = pd.DataFrame({
        model: df.set_index("class")["percentage"]
        for model, df in distributions.items()
    })

    table = table.reindex(CLASSES)

    table.to_csv(
        OUTPUT_DIR / "class_distribution_comparison.csv"
    )

    plt.figure(figsize=(13, 8))

    sns.heatmap(
        table,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={
            "label": "Predicted patch percentage (%)"
        },
    )

    plt.title(
        "Predicted Land-Cover Distribution Across Models"
    )

    plt.xlabel("Spectral Configuration")
    plt.ylabel("Land-Cover Class")
    plt.xticks(rotation=25, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    ax = table.T.plot(
        kind="bar",
        stacked=True,
        figsize=(14, 7),
        color=COLORS,
        width=0.7,
    )

    ax.set_title(
        "Predicted Land-Cover Composition"
    )

    ax.set_ylabel("Predicted patch percentage (%)")
    ax.set_xlabel("Spectral Configuration")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=20, ha="right")

    plt.legend(
        title="Land-Cover Class",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution_stacked.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_confidence_comparison(summary):

    x = np.arange(len(summary))
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 6))

    bars1 = ax.bar(
        x - width / 2,
        summary["mean_confidence"] * 100,
        width,
        label="Mean Confidence",
        color="#4C72B0",
    )

    bars2 = ax.bar(
        x + width / 2,
        summary["median_confidence"] * 100,
        width,
        label="Median Confidence",
        color="#55A868",
    )

    ax.bar_label(bars1, fmt="%.2f", padding=3)
    ax.bar_label(bars2, fmt="%.2f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(
        summary["model"],
        rotation=20,
        ha="right",
    )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Softmax Confidence (%)")

    ax.set_title(
        "Prediction Confidence Across Spectral Configurations"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confidence_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(
        summary["model"],
        summary["below_70_percentage"],
        color="#DD8452",
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=3)

    ax.set_ylim(
        0,
        summary["below_70_percentage"].max() + 10,
    )

    ax.set_ylabel("Percentage of Valid Patches (%)")

    ax.set_title(
        "Predictions Below 70% Softmax Confidence"
    )

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "low_confidence_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_model_agreement(predictions):

    labels = list(predictions.keys())

    reference = predictions[labels[0]]

    for label in labels:

        current = predictions[label]

        if (
            current["map"].shape != reference["map"].shape
            or current["crs"] != reference["crs"]
            or not current["transform"].almost_equals(
                reference["transform"]
            )
        ):
            raise ValueError(
                f"Spatial alignment mismatch: {label}"
            )

    agreement = np.full(
        (len(labels), len(labels)),
        np.nan,
    )

    for i, model_a in enumerate(labels):

        for j, model_b in enumerate(labels):

            map_a = predictions[model_a]["map"]
            map_b = predictions[model_b]["map"]

            valid = (
                np.isin(map_a, np.arange(10))
                & np.isin(map_b, np.arange(10))
            )

            if valid.any():

                agreement[i, j] = (
                    np.mean(
                        map_a[valid] == map_b[valid]
                    ) * 100
                )

    agreement_df = pd.DataFrame(
        agreement,
        index=labels,
        columns=labels,
    )

    agreement_df.to_csv(
        OUTPUT_DIR / "model_agreement.csv"
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        agreement_df,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        square=True,
        linewidths=0.5,
        cbar_kws={
            "label": "Spatial prediction agreement (%)"
        },
    )

    plt.title(
        "Pairwise Land-Cover Prediction Agreement"
    )

    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_agreement_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\n--- Pairwise Model Agreement (%) ---")
    print(agreement_df.round(2).to_string())


def main():

    print("\n--- Sentinel-2 Model Comparison ---")

    distributions, predictions, summary = load_results()

    summary.to_csv(
        OUTPUT_DIR / "confidence_summary.csv",
        index=False,
    )

    print("\n--- Confidence Summary ---")
    print(summary.round(4).to_string(index=False))

    print("\nGenerating comparison figures...")

    plot_map_comparison()
    plot_class_distribution(distributions)
    plot_confidence_comparison(summary)
    plot_model_agreement(predictions)

    print("\n--- Comparison Completed ---")
    print("Results saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

