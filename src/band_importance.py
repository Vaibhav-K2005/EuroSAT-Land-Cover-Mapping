
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from dataset import EuroSATDataset
from model_factory import build_model


ROOT = Path(__file__).resolve().parents[1]

RUN_NAME = "resnet18_all"
BATCH_SIZE = 64
REPEATS = 5
SEED = 42

BAND_NAMES = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B09", "B10", "B11", "B12", "B8A"
]

BAND_DESCRIPTIONS = [
    "Coastal Aerosol",
    "Blue",
    "Green",
    "Red",
    "Red Edge 1",
    "Red Edge 2",
    "Red Edge 3",
    "Near Infrared",
    "Water Vapour",
    "Cirrus",
    "SWIR 1",
    "SWIR 2",
    "Narrow NIR"
]


@torch.inference_mode()
def evaluate(
    model,
    images,
    labels,
    device,
    band_index=None,
    permutation=None
):
    predictions = []

    for start in range(0, len(images), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(images))

        batch = images[start:end].clone()

        if band_index is not None:
            batch[:, band_index] = images[
                permutation[start:end], band_index
            ]

        batch = batch.to(device)

        outputs = model(batch)
        predicted = outputs.argmax(dim=1)

        predictions.extend(
            predicted.cpu().numpy()
        )

    accuracy = accuracy_score(
        labels, predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        labels=list(range(10)),
        zero_division=0
    )

    return accuracy, macro_f1


def main():

    print("\n--- Spectral Band Importance Analysis ---")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Model:", RUN_NAME)

    output_dir = (
        ROOT / "results" / "band_importance"
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    checkpoint_path = (
        ROOT / "models" /
        RUN_NAME / "best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    assert checkpoint["bands"] == "all"
    assert checkpoint["in_channels"] == 13
    assert checkpoint["band_indices"] == list(range(13))

    model = build_model(
        architecture=checkpoint["architecture"],
        in_channels=checkpoint["in_channels"],
        num_classes=checkpoint["num_classes"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dataset = EuroSATDataset(
        split="val",
        bands="all",
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )

    print("\nLoading validation dataset into RAM...")

    image_batches = []
    label_batches = []

    for images, labels in tqdm(loader):
        image_batches.append(images)
        label_batches.append(labels)

    images = torch.cat(image_batches, dim=0)
    labels = torch.cat(label_batches).numpy()

    del image_batches, label_batches

    print("Dataset shape:", tuple(images.shape))
    print("Validation images:", len(images))

    print("\nEvaluating original dataset...")

    baseline_accuracy, baseline_f1 = evaluate(
        model, images, labels, device
    )

    print(f"Baseline accuracy: {baseline_accuracy:.6f}")
    print(f"Baseline macro F1: {baseline_f1:.6f}")

    results = []
    detailed_results = []

    for band_index, band_name in enumerate(BAND_NAMES):

        print(
            f"\nBand {band_index + 1}/13: "
            f"{band_name} - "
            f"{BAND_DESCRIPTIONS[band_index]}"
        )

        accuracy_drops = []
        f1_drops = []

        for repeat in range(REPEATS):

            generator = torch.Generator()
            generator.manual_seed(SEED + repeat)

            permutation = torch.randperm(
                len(images),
                generator=generator
            )

            accuracy, macro_f1 = evaluate(
                model,
                images,
                labels,
                device,
                band_index=band_index,
                permutation=permutation
            )

            accuracy_drop = baseline_accuracy - accuracy
            f1_drop = baseline_f1 - macro_f1

            accuracy_drops.append(accuracy_drop)
            f1_drops.append(f1_drop)

            detailed_results.append({
                "band": band_name,
                "repeat": repeat + 1,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "accuracy_drop": accuracy_drop,
                "f1_drop": f1_drop
            })

            print(
                f"Repeat {repeat + 1}/{REPEATS} | "
                f"Accuracy: {accuracy:.4f} | "
                f"F1: {macro_f1:.4f} | "
                f"F1 drop: {f1_drop:.4f}"
            )

        results.append({
            "band": band_name,
            "description": BAND_DESCRIPTIONS[band_index],
            "mean_accuracy_drop": np.mean(accuracy_drops),
            "std_accuracy_drop": np.std(accuracy_drops, ddof=1),
            "mean_f1_drop": np.mean(f1_drops),
            "std_f1_drop": np.std(f1_drops, ddof=1)
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "mean_f1_drop",
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0, "rank", np.arange(1, len(results_df) + 1)
    )

    results_df.to_csv(
        output_dir / "band_importance.csv",
        index=False
    )

    pd.DataFrame(detailed_results).to_csv(
        output_dir / "permutation_runs.csv",
        index=False
    )

    summary = {
        "model": RUN_NAME,
        "split": "val",
        "validation_images": len(images),
        "baseline_accuracy": float(baseline_accuracy),
        "baseline_macro_f1": float(baseline_f1),
        "repeats": REPEATS,
        "seed": SEED
    }

    with open(
        output_dir / "baseline_metrics.json", "w"
    ) as file:
        json.dump(summary, file, indent=4)

    plot_df = results_df.sort_values(
        "mean_f1_drop"
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        plot_df["band"] + " - " + plot_df["description"],
        plot_df["mean_f1_drop"] * 100,
        xerr=plot_df["std_f1_drop"] * 100,
        capsize=4,
        color="steelblue"
    )

    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel("Mean Macro F1 Drop (Percentage Points)")
    plt.ylabel("Spectral Band")

    plt.title(
        "Individual Spectral Band Importance\n"
        "ResNet18 - EuroSAT Validation Set"
    )

    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        output_dir / "band_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n--- Final Band Importance Ranking ---")

    print(
        results_df.round(6).to_string(index=False)
    )

    print("\nAnalysis completed successfully.")
    print("Results saved at:", output_dir)


if __name__ == "__main__":
    main()
