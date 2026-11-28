from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]

SEED = 42

EXPERIMENTS = [
    ("resnet18", "no_re_nir"),
    ("resnet18", "no_swir"),
    ("resnet18", "rgb_noise")
]


def main():

    print("\n--- Additional Proposal Experiments ---")
    print("Random seed:", SEED)
    print("Total experiments:", len(EXPERIMENTS))

    # Check all experiment paths before training
    for architecture, bands in EXPERIMENTS:

        run_name = f"{architecture}_{bands}"

        model_dir = ROOT / "models" / run_name
        results_dir = ROOT / "results" / run_name

        if model_dir.exists() or results_dir.exists():

            raise FileExistsError(
                f"Experiment already exists: {run_name}. "
                "Stopping to prevent overwriting."
            )

    total_start = time.time()

    for index, (architecture, bands) in enumerate(
        EXPERIMENTS, start=1
    ):

        run_name = f"{architecture}_{bands}"

        print("\n" + "=" * 60, flush=True)

        print(
            f"Experiment {index}/{len(EXPERIMENTS)}",
            flush=True
        )

        print("Run name:", run_name, flush=True)

        print("=" * 60, flush=True)

        command = [
            sys.executable,
            str(ROOT / "src" / "train.py"),
            "--architecture", architecture,
            "--bands", bands,
            "--epochs", "30",
            "--batch-size", "64",
            "--lr", "0.001",
            "--workers", "4",
            "--patience", "7",
            "--seed", str(SEED),
            "--run-name", run_name
        ]

        start = time.time()

        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

        elapsed = (time.time() - start) / 60

        print(
            f"\nCompleted: {run_name}",
            flush=True
        )

        print(
            f"Training time: {elapsed:.2f} minutes",
            flush=True
        )

    total_minutes = (time.time() - total_start) / 60

    print("\n" + "=" * 60)

    print("ALL PROPOSAL EXPERIMENTS COMPLETED")

    print(
        f"Total execution time: "
        f"{total_minutes:.2f} minutes"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()