from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import rasterio

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

SPLITS = ROOT / "dataset" / "splits"

OUTPUT = ROOT / "results" / "baseline_controls"

SEED = 42


def extract_features(df, split):

    features = []

    for path in tqdm(
        df["image_path"],
        desc=f"Extracting {split} features"
    ):

        with rasterio.open(ROOT / path) as src:

            image = src.read().astype(np.float32)

        assert image.shape == (13, 64, 64)

        # One mean value per spectral band
        band_means = image.mean(axis=(1, 2))

        features.append(band_means)

    features = np.asarray(
        features,
        dtype=np.float32
    )

    assert np.isfinite(features).all()

    return features


def evaluate_baseline(
    name,
    y_true,
    y_pred,
    class_names
):

    accuracy = accuracy_score(
        y_true, y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(10)),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(10)),
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(10)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT / f"{name}_classification_report.csv"
    )

    print(f"\n--- {name} ---")

    print(f"Accuracy: {accuracy * 100:.4f}%")
    print(f"Macro F1: {macro_f1:.6f}")
    print(f"Weighted F1: {weighted_f1:.6f}")

    return {
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "test_images": len(y_true)
    }


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Baseline Controls ---")
    print("Random seed:", SEED)

    train_df = pd.read_csv(
        SPLITS / "train.csv"
    )

    test_df = pd.read_csv(
        SPLITS / "test.csv"
    )

    with open(
        SPLITS / "class_mapping.json"
    ) as f:

        mapping = json.load(f)

    class_names = [
        name for name, index in sorted(
            mapping.items(),
            key=lambda item: item[1]
        )
    ]

    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    results = []

    # Majority-class baseline
    majority_class = int(
        np.bincount(y_train).argmax()
    )

    majority_predictions = np.full(
        len(y_test),
        majority_class
    )

    print(
        "\nMajority class:",
        class_names[majority_class]
    )

    majority_metrics = evaluate_baseline(
        "majority_class",
        y_test,
        majority_predictions,
        class_names
    )

    results.append(majority_metrics)

    # Random Forest baseline
    print("\nExtracting spectral features...")

    X_train = extract_features(
        train_df, "train"
    )

    X_test = extract_features(
        test_df, "test"
    )

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        n_jobs=2
    )

    print("\nTraining Random Forest...")

    start = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start

    rf_predictions = model.predict(X_test)

    rf_metrics = evaluate_baseline(
        "random_forest",
        y_test,
        rf_predictions,
        class_names
    )

    rf_metrics["training_time_seconds"] = (
        training_time
    )

    results.append(rf_metrics)

    predictions = test_df.copy()

    predictions["majority_prediction"] = (
        majority_predictions
    )

    predictions["random_forest_prediction"] = (
        rf_predictions
    )

    predictions.to_csv(
        OUTPUT / "baseline_predictions.csv",
        index=False
    )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT / "baseline_summary.csv",
        index=False
    )

    print("\n--- Baseline Comparison ---")

    print(summary.to_string(index=False))

    print("\nBaseline controls completed.")

    print("Results saved at:", OUTPUT)


if __name__ == "__main__":
    main()