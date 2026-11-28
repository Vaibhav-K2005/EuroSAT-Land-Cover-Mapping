import subprocess
import sys
import time

from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = [
    ("baseline_cnn", "all"),
    ("baseline_cnn", "rgb"),
    ("resnet18", "all"),
    ("resnet18", "rgb"),
    ("resnet18", "rgb_nir"),
    ("resnet18", "rgb_nir_swir"),
    ("resnet18", "surface_bands")
]

EPOCHS = 30
BATCH_SIZE = 64
SEED = 42


def main():

    start_time = time.perf_counter()

    print("\n--- Automated Experiment Pipeline ---")
    print("Total experiments:", len(EXPERIMENTS))
    print("Epochs per experiment:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Random seed:", SEED)

    for index, (architecture, bands) in enumerate(
        EXPERIMENTS, start=1
    ):

        run_name = f"{architecture}_{bands}"

        checkpoint = (
            ROOT / "models"
            / run_name
            / "best_model.pth"
        )

        print("\n" + "=" * 70)
        print(f"Experiment {index}/{len(EXPERIMENTS)}")
        print("Run:", run_name)
        print("Started:", datetime.now())
        print("=" * 70, flush=True)

        # Avoid overwriting an existing experiment.
        if checkpoint.exists():

            print(
                f"Checkpoint already exists: {checkpoint}"
            )

            print(
                "Stopping to avoid overwriting results. "
                "Verify whether this run is complete."
            )

            sys.exit(1)

        command = [
            sys.executable,
            str(ROOT / "src" / "train.py"),
            "--architecture", architecture,
            "--bands", bands,
            "--epochs", str(EPOCHS),
            "--batch-size", str(BATCH_SIZE),
            "--seed", str(SEED),
            "--run-name", run_name
        ]

        experiment_start = time.perf_counter()

        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

        duration = (
            time.perf_counter() - experiment_start
        ) / 60

        print(
            f"\nCompleted: {run_name}"
        )

        print(
            f"Duration: {duration:.2f} minutes",
            flush=True
        )

    total_hours = (
        time.perf_counter() - start_time
    ) / 3600

    print("\n" + "=" * 70)
    print("ALL TRAINING EXPERIMENTS COMPLETED")
    print(f"Total duration: {total_hours:.2f} hours")
    print("=" * 70)


if __name__ == "__main__":
    main()