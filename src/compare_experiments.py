import json
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = [
    "baseline_cnn_rgb",
    "baseline_cnn_all",
    "resnet18_rgb",
    "resnet18_rgb_nir",
    "resnet18_rgb_nir_swir",
    "resnet18_surface_bands",
    "resnet18_all",
    "resnet18_no_re_nir",
    "resnet18_no_swir",
    "resnet18_rgb_noise"
]


def main():

    rows = []

    for experiment in EXPERIMENTS:

        metrics_path = (
            ROOT / "results"
            / experiment
            / "test_metrics.json"
        )

        history_path = (
            ROOT / "results"
            / experiment
            / "history.csv"
        )

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        history = pd.read_csv(history_path)

        rows.append({
            "Experiment": experiment,
            "Architecture": metrics["architecture"],
            "Bands": metrics["bands"],
            "Channels": metrics["input_channels"],
            "Parameters": metrics["parameters"],
            "Epochs Trained": len(history),
            "Best Epoch": metrics["best_epoch"],
            "Validation Accuracy (%)":
                metrics["validation_accuracy"] * 100,
            "Validation Macro F1":
                metrics["validation_macro_f1"],
            "Test Accuracy (%)":
                metrics["test_accuracy"] * 100,
            "Test Macro F1":
                metrics["test_macro_f1"],
            "Test Weighted F1":
                metrics["test_weighted_f1"],
            "Correct Predictions":
                metrics["correct_predictions"],
            "Incorrect Predictions":
                metrics["incorrect_predictions"],
            "Inference (ms/image)":
                metrics["inference_ms_per_image"],
            "Epoch Time Sum (min)":
                history["epoch_time"].sum() / 60
        })

    df = pd.DataFrame(rows)

    output_dir = ROOT / "results" / "comparison"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "experiment_comparison.csv"
    )

    df.to_csv(output_path, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)

    print("\n--- Complete Experiment Comparison ---\n")

    print(
        df[[
            "Experiment",
            "Channels",
            "Best Epoch",
            "Validation Accuracy (%)",
            "Test Accuracy (%)",
            "Test Macro F1",
            "Incorrect Predictions",
            "Inference (ms/image)",
            "Epoch Time Sum (min)"
        ]].round(4).to_string(index=False)
    )

    print("\nResults saved at:", output_path)


if __name__ == "__main__":
    main()