
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "CNN RGB": "baseline_cnn_rgb",
    "CNN All": "baseline_cnn_all",
    "ResNet RGB": "resnet18_rgb",
    "ResNet RGB+NIR": "resnet18_rgb_nir",
    "ResNet RGB+NIR+SWIR": "resnet18_rgb_nir_swir",
    "ResNet Surface": "resnet18_surface_bands",
    "ResNet All": "resnet18_all",
}

RESNET_MODELS = [
    name for name in MODELS
    if name.startswith("ResNet")
]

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

PRIMARY_MODEL = "ResNet All"
SEED = 42
SAMPLE_COUNT = 12
HIGH_CONFIDENCE_THRESHOLD = 0.90


def save_figure(fig, filename):

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


def load_rgb(image_path):

    with rasterio.open(ROOT / image_path) as src:

        # EuroSAT band order: B04, B03, B02
        rgb = src.read([4, 3, 2]).astype(np.float32)

    rgb = np.transpose(rgb, (1, 2, 0))

    # Contrast stretching for visualization only.
    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    rgb = (rgb - low) / max(high - low, 1e-8)

    return np.clip(rgb, 0, 1)


def load_predictions():

    predictions = {}
    reference = None

    required_columns = {
        "image_path",
        "class_name",
        "label",
        "predicted_label",
        "predicted_class",
        "confidence",
        "correct"
    }

    for name, run_name in MODELS.items():

        path = (
            RESULTS_DIR /
            run_name /
            "test_predictions.csv"
        )

        df = pd.read_csv(path)

        if not required_columns.issubset(df.columns):
            raise ValueError(
                f"Missing columns in {path}"
            )

        if df["image_path"].duplicated().any():
            raise ValueError(
                f"Duplicate image paths: {name}"
            )

        df = df.set_index("image_path").sort_index()

        if not df["label"].isin(range(10)).all():
            raise ValueError(f"Invalid labels: {name}")

        if not df["predicted_label"].isin(range(10)).all():
            raise ValueError(
                f"Invalid predicted labels: {name}"
            )

        if not df["confidence"].between(0, 1).all():
            raise ValueError(
                f"Invalid confidence values: {name}"
            )

        # Recalculate correctness from numeric labels.
        df["correct"] = (
            df["label"] == df["predicted_label"]
        )

        if reference is None:
            reference = df
        else:

            if not reference.index.equals(df.index):
                raise ValueError(
                    f"Different test images: {name}"
                )

            if not reference["label"].equals(df["label"]):
                raise ValueError(
                    f"Different ground truth: {name}"
                )

        predictions[name] = df

        print(
            f"Loaded: {name} | "
            f"Images: {len(df)} | "
            f"Errors: {(~df['correct']).sum()}"
        )

    return predictions


def plot_samples(
    samples,
    title,
    filename,
    subtitle_function
):

    if samples.empty:

        print(f"No samples available: {filename}")
        return

    samples = samples.head(SAMPLE_COUNT)

    columns = 4
    rows = int(np.ceil(len(samples) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(17, rows * 4.3),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (image_path, row) in zip(
        axes.flat,
        samples.iterrows()
    ):

        rgb = load_rgb(image_path)

        ax.imshow(rgb)

        ax.set_title(
            subtitle_function(row),
            fontsize=10
        )

    fig.suptitle(title, fontsize=17)

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    save_figure(fig, filename)


def main():

    print("\n--- EuroSAT Classification Error Analysis ---")

    predictions = load_predictions()

    primary = predictions[PRIMARY_MODEL]

    # --------------------------------------------------
    # 1. Overall error summary
    # --------------------------------------------------

    summary_rows = []

    for name, df in predictions.items():

        errors = df[~df["correct"]]

        high_confidence_errors = errors[
            errors["confidence"] >=
            HIGH_CONFIDENCE_THRESHOLD
        ]

        summary_rows.append({
            "model": name,
            "test_images": len(df),
            "correct_predictions": int(
                df["correct"].sum()
            ),
            "incorrect_predictions": len(errors),
            "accuracy_percent": (
                df["correct"].mean() * 100
            ),
            "error_rate_percent": (
                len(errors) / len(df) * 100
            ),
            "mean_correct_confidence": (
                df.loc[
                    df["correct"], "confidence"
                ].mean()
            ),
            "mean_incorrect_confidence": (
                errors["confidence"].mean()
            ),
            "high_confidence_errors": (
                len(high_confidence_errors)
            ),
            "high_confidence_error_percentage": (
                len(high_confidence_errors)
                / len(errors) * 100
                if len(errors) else 0
            )
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        OUTPUT_DIR / "error_summary.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=summary_df,
        x="model",
        y="incorrect_predictions",
        color="steelblue",
        ax=ax
    )

    for container in ax.containers:
        ax.bar_label(container)

    ax.set_title("Incorrect Predictions Across Models")
    ax.set_xlabel("Model")
    ax.set_ylabel("Number of incorrect predictions")

    plt.xticks(rotation=25, ha="right")

    save_figure(fig, "model_error_comparison.png")

    # --------------------------------------------------
    # 2. Most frequently confused class pairs
    # --------------------------------------------------

    confusion_rows = []

    for name, df in predictions.items():

        errors = df[~df["correct"]]

        counts = (
            errors.groupby([
                "class_name",
                "predicted_class"
            ])
            .size()
            .reset_index(name="count")
        )

        counts.insert(0, "model", name)

        confusion_rows.append(counts)

    confusion_df = pd.concat(
        confusion_rows,
        ignore_index=True
    )

    confusion_df = confusion_df.sort_values(
        ["model", "count"],
        ascending=[True, False]
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "confused_class_pairs.csv",
        index=False
    )

    top_pairs = confusion_df[
        confusion_df["model"] == PRIMARY_MODEL
    ].nlargest(15, "count").copy()

    top_pairs["pair"] = (
        top_pairs["class_name"]
        + " → "
        + top_pairs["predicted_class"]
    )

    if not top_pairs.empty:

        fig, ax = plt.subplots(figsize=(12, 8))

        sns.barplot(
            data=top_pairs,
            x="count",
            y="pair",
            color="steelblue",
            ax=ax
        )

        for container in ax.containers:
            ax.bar_label(container)

        ax.set_title(
            "Most Frequent Classification Errors\n"
            "ResNet18 — All 13 Bands"
        )

        ax.set_xlabel("Number of errors")
        ax.set_ylabel("Actual → Predicted")

        save_figure(fig, "top_confused_classes.png")

    # --------------------------------------------------
    # 3. Random misclassified samples
    # --------------------------------------------------

    primary_errors = primary[
        ~primary["correct"]
    ].copy()

    primary_errors.to_csv(
        OUTPUT_DIR / "resnet18_all_errors.csv"
    )

    random_errors = primary_errors.sample(
        n=min(SAMPLE_COUNT, len(primary_errors)),
        random_state=SEED
    )

    def error_subtitle(row):

        return (
            f"Actual: {row['class_name']}\n"
            f"Predicted: {row['predicted_class']}\n"
            f"Confidence: {row['confidence']:.1%}"
        )

    plot_samples(
        random_errors,
        "Random Misclassified EuroSAT Samples",
        "misclassified_samples.png",
        error_subtitle
    )

    # --------------------------------------------------
    # 4. High-confidence errors
    # --------------------------------------------------

    confident_errors = primary_errors[
        primary_errors["confidence"] >=
        HIGH_CONFIDENCE_THRESHOLD
    ].sort_values(
        "confidence",
        ascending=False
    )

    confident_errors.to_csv(
        OUTPUT_DIR / "high_confidence_errors.csv"
    )

    plot_samples(
        confident_errors,
        "High-Confidence Incorrect Predictions",
        "high_confidence_errors.png",
        error_subtitle
    )

    # --------------------------------------------------
    # 5. Class-wise error comparison
    # --------------------------------------------------

    class_error_rates = {}

    for name, df in predictions.items():

        rates = (
            (1 - df.groupby("class_name")["correct"].mean())
            * 100
        )

        class_error_rates[name] = rates.reindex(
            CLASS_NAMES
        )

    class_error_df = pd.DataFrame(class_error_rates)

    class_error_df.to_csv(
        OUTPUT_DIR / "classwise_error_rates.csv"
    )

    fig, ax = plt.subplots(figsize=(15, 9))

    sns.heatmap(
        class_error_df,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.5,
        vmin=0,
        cbar_kws={"label": "Class error rate (%)"},
        ax=ax
    )

    ax.set_title(
        "Class-wise Error Rates Across Spectral Configurations"
    )

    ax.set_xlabel("Model")
    ax.set_ylabel("Actual class")

    plt.xticks(rotation=30, ha="right")

    save_figure(
        fig,
        "classwise_error_comparison.png"
    )

    # --------------------------------------------------
    # 6. Per-class improvements relative to RGB
    # --------------------------------------------------

    improvement_df = pd.DataFrame({
        name: (
            class_error_df["ResNet RGB"]
            - class_error_df[name]
        )
        for name in RESNET_MODELS
        if name != "ResNet RGB"
    })

    improvement_df.to_csv(
        OUTPUT_DIR / "classwise_error_reduction.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        improvement_df,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        linewidths=0.5,
        cbar_kws={
            "label": "Error reduction (percentage points)"
        },
        ax=ax
    )

    ax.set_title(
        "Class-wise Error Reduction Relative to RGB ResNet18"
    )

    ax.set_xlabel("Multispectral model")
    ax.set_ylabel("Actual class")

    plt.xticks(rotation=25, ha="right")

    save_figure(
        fig,
        "classwise_error_reduction.png"
    )

    # --------------------------------------------------
    # 7. Paired prediction improvements and regressions
    # --------------------------------------------------

    rgb = predictions["ResNet RGB"]

    paired_rows = []

    for name in RESNET_MODELS:

        if name == "ResNet RGB":
            continue

        current = predictions[name]

        both_correct = (
            rgb["correct"] & current["correct"]
        )

        corrected = (
            ~rgb["correct"] & current["correct"]
        )

        regressed = (
            rgb["correct"] & ~current["correct"]
        )

        both_wrong = (
            ~rgb["correct"] & ~current["correct"]
        )

        paired_rows.append({
            "model": name,
            "both_correct": int(both_correct.sum()),
            "rgb_wrong_multispectral_correct": int(
                corrected.sum()
            ),
            "rgb_correct_multispectral_wrong": int(
                regressed.sum()
            ),
            "both_wrong": int(both_wrong.sum()),
            "net_corrected_predictions": int(
                corrected.sum() - regressed.sum()
            )
        })

    paired_df = pd.DataFrame(paired_rows)

    paired_df.to_csv(
        OUTPUT_DIR / "paired_model_comparison.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(paired_df))
    width = 0.35

    ax.bar(
        x - width / 2,
        paired_df["rgb_wrong_multispectral_correct"],
        width,
        label="RGB errors corrected",
        color="seagreen"
    )

    ax.bar(
        x + width / 2,
        paired_df["rgb_correct_multispectral_wrong"],
        width,
        label="New errors introduced",
        color="indianred"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        paired_df["model"],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("Number of test images")
    ax.set_title("Multispectral Improvements and Regressions")
    ax.legend()

    for container in ax.containers:
        ax.bar_label(container)

    save_figure(
        fig,
        "paired_model_comparison.png"
    )

    # --------------------------------------------------
    # 8. Visual examples of multispectral improvements
    # --------------------------------------------------

    corrected_mask = (
        ~rgb["correct"] & primary["correct"]
    )

    corrected_samples = primary.loc[
        corrected_mask
    ].copy()

    corrected_samples["rgb_prediction"] = (
        rgb.loc[corrected_mask, "predicted_class"]
    )

    corrected_samples["rgb_confidence"] = (
        rgb.loc[corrected_mask, "confidence"]
    )

    corrected_samples.to_csv(
        OUTPUT_DIR / "multispectral_improvements.csv"
    )

    selected = corrected_samples.sample(
        n=min(SAMPLE_COUNT, len(corrected_samples)),
        random_state=SEED
    )

    def improvement_subtitle(row):

        return (
            f"Actual: {row['class_name']}\n"
            f"RGB: {row['rgb_prediction']} (Wrong)\n"
            f"13 bands: {row['predicted_class']} (Correct)"
        )

    plot_samples(
        selected,
        "Examples Corrected by Multispectral Information",
        "multispectral_improvements.png",
        improvement_subtitle
    )

    # --------------------------------------------------
    # 9. Common failure cases across all ResNet models
    # --------------------------------------------------

    common_failure_mask = pd.Series(
        True,
        index=primary.index
    )

    for name in RESNET_MODELS:

        common_failure_mask &= (
            ~predictions[name]["correct"]
        )

    common_failures = primary.loc[
        common_failure_mask
    ].copy()

    for name in RESNET_MODELS:

        common_failures[f"{name}_prediction"] = (
            predictions[name].loc[
                common_failure_mask,
                "predicted_class"
            ]
        )

        common_failures[f"{name}_confidence"] = (
            predictions[name].loc[
                common_failure_mask,
                "confidence"
            ]
        )

    common_failures.to_csv(
        OUTPUT_DIR / "common_failure_samples.csv"
    )

    selected_failures = common_failures.sample(
        n=min(SAMPLE_COUNT, len(common_failures)),
        random_state=SEED
    )

    def failure_subtitle(row):

        return (
            f"Actual: {row['class_name']}\n"
            f"RGB: {row['ResNet RGB_prediction']}\n"
            f"6 bands: {row['ResNet RGB+NIR+SWIR_prediction']}\n"
            f"13 bands: {row['ResNet All_prediction']}"
        )

    plot_samples(
        selected_failures,
        "Samples Misclassified by All Five ResNet18 Models",
        "common_failure_samples.png",
        failure_subtitle
    )

    # --------------------------------------------------
    # 10. Final summary
    # --------------------------------------------------

    print("\n--- Overall Error Summary ---")

    print(
        summary_df.round(4).to_string(index=False)
    )

    print("\n--- Top Confused Class Pairs: ResNet All ---")

    print(
        top_pairs[
            ["class_name", "predicted_class", "count"]
        ].to_string(index=False)
    )

    print("\n--- Class-wise Error Rates (%) ---")

    print(class_error_df.round(2).to_string())

    print("\n--- Paired Model Comparison ---")

    print(paired_df.to_string(index=False))

    print("\n--- Common Failure Analysis ---")

    print(
        "Images misclassified by all five ResNet models:",
        len(common_failures)
    )

    print(
        "Images corrected by 13-band model:",
        len(corrected_samples)
    )

    print(
        "High-confidence errors (>=90%):",
        len(confident_errors)
    )

    print("\n--- Error Analysis Completed ---")

    print("Results saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
