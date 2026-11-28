from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from tqdm import tqdm

from dataset import EuroSATDataset, BAND_CONFIGS
from model_factory import build_model


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        default="baseline_cnn_all"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model_path = (
        ROOT / "models"
        / args.run_name
        / "best_model.pth"
    )

    output_dir = (
        ROOT / "results" / args.run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load trained checkpoint
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    bands = checkpoint["bands"]

    assert checkpoint["band_indices"] == BAND_CONFIGS[bands]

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
        ROOT / "dataset"
        / "splits"
        / "class_mapping.json"
    ) as f:

        class_mapping = json.load(f)

    class_names = [
        name for name, index in sorted(
            class_mapping.items(),
            key=lambda item: item[1]
        )
    ]

    # Load test dataset
    test_dataset = EuroSATDataset(
        split="test",
        bands=bands,
        augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda"
    )

    print("\n--- Evaluation Configuration ---")

    print("Experiment:", args.run_name)
    print("Device:", device)
    print("Bands:", bands)
    print("Best epoch:", checkpoint["epoch"])
    print("Test images:", len(test_dataset))

    print(
        "Best validation accuracy:",
        checkpoint["val_accuracy"]
    )

    print(
        "Best validation F1:",
        checkpoint["val_f1"]
    )

    all_labels = []
    all_predictions = []
    all_confidences = []

    inference_time = 0.0

    # GPU warm-up
    dummy = torch.zeros(
        1,
        checkpoint["in_channels"],
        64,
        64,
        device=device
    )

    with torch.inference_mode():

        for _ in range(10):
            model(dummy)

        if device.type == "cuda":
            torch.cuda.synchronize()

        for images, labels in tqdm(
            test_loader,
            desc="Evaluating"
        ):

            images = images.to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            outputs = model(images)

            if device.type == "cuda":
                torch.cuda.synchronize()

            inference_time += (
                time.perf_counter() - start
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidences, predictions = (
                probabilities.max(dim=1)
            )

            all_labels.extend(labels.tolist())

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_confidences.extend(
                confidences.cpu().tolist()
            )

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    correct = int((y_true == y_pred).sum())

    incorrect = len(y_true) - correct

    print("\n--- Test Results ---")

    print(f"Accuracy: {accuracy * 100:.4f}%")
    print(f"Macro F1: {macro_f1:.6f}")
    print(f"Weighted F1: {weighted_f1:.6f}")
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)

    print(
        "Average inference time:",
        f"{inference_time / len(y_true) * 1000:.4f}",
        "ms/image"
    )

    print(
        "Throughput:",
        f"{len(y_true) / inference_time:.2f}",
        "images/sec"
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_dir / "classification_report.csv"
    )

    print("\n--- Classification Report ---")

    print(report_df.round(4))

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("Test Set Confusion Matrix")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Per-class F1 score graph
    class_f1 = [
        report[name]["f1-score"]
        for name in class_names
    ]

    plt.figure(figsize=(12, 6))

    plt.bar(class_names, class_f1)

    plt.ylim(0, 1.05)

    plt.ylabel("F1 Score")
    plt.title("Per-Class Test F1 Scores")

    plt.axhline(
        macro_f1,
        linestyle="--",
        color="red",
        label=f"Macro F1 = {macro_f1:.4f}"
    )

    for i, score in enumerate(class_f1):

        plt.text(
            i,
            score + 0.01,
            f"{score:.3f}",
            ha="center",
            fontsize=9
        )

    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "per_class_f1.png",
        dpi=300
    )

    plt.close()

    # Save individual predictions
    predictions_df = test_dataset.data.copy()

    predictions_df["predicted_label"] = y_pred

    predictions_df["predicted_class"] = [
        class_names[i] for i in y_pred
    ]

    predictions_df["confidence"] = all_confidences

    predictions_df["correct"] = y_true == y_pred

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    predictions_df[
        ~predictions_df["correct"]
    ].to_csv(
        output_dir / "misclassified_images.csv",
        index=False
    )

    # Save summary
    summary = {
        "experiment": args.run_name,
        "architecture": checkpoint["architecture"],
        "bands": bands,
        "input_channels": checkpoint["in_channels"],
        "best_epoch": checkpoint["epoch"],
        "validation_accuracy": checkpoint["val_accuracy"],
        "validation_macro_f1": checkpoint["val_f1"],
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "test_images": len(y_true),
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "inference_ms_per_image": (
            inference_time / len(y_true) * 1000
        ),
        "parameters": sum(
            p.numel() for p in model.parameters()
        )
    }

    with open(
        output_dir / "test_metrics.json",
        "w"
    ) as f:

        json.dump(summary, f, indent=4)

    print("\nEvaluation completed successfully.")
    print("Results saved at:", output_dir)


if __name__ == "__main__":
    main()