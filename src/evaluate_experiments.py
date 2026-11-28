import subprocess
import sys
import time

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

    start_time = time.perf_counter()

    # Verify all checkpoints exist
    for run_name in EXPERIMENTS:

        checkpoint = (
            ROOT / "models"
            / run_name
            / "best_model.pth"
        )

        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

    print("\n--- Automated Model Evaluation ---")
    print("Total experiments:", len(EXPERIMENTS))

    for index, run_name in enumerate(
        EXPERIMENTS, start=1
    ):

        print("\n" + "=" * 70)
        print(
            f"Evaluating {index}/{len(EXPERIMENTS)}"
        )
        print("Experiment:", run_name)
        print("=" * 70, flush=True)

        command = [
            sys.executable,
            str(ROOT / "src" / "evaluate.py"),
            "--run-name", run_name,
            "--batch-size", "64",
            "--workers", "4"
        ]

        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

    duration = (
        time.perf_counter() - start_time
    ) / 60

    print("\n" + "=" * 70)
    print("ALL MODEL EVALUATIONS COMPLETED")
    print(f"Total duration: {duration:.2f} minutes")
    print("=" * 70)


if __name__ == "__main__":
    main()