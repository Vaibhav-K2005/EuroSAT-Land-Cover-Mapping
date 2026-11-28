from pathlib import Path
import argparse
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from sklearn.metrics import f1_score
from tqdm import tqdm

from dataset import (
    BAND_CONFIGS,
    get_dataloaders,
    get_input_channels
)
from model_factory import build_model, ARCHITECTURES


ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress:

        images = images.to(
            device, non_blocking=True
        )

        labels = labels.to(
            device, non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        predictions = outputs.argmax(dim=1)

        running_loss += loss.item() * labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            acc=f"{100 * correct / total:.2f}%"
        )

    return (
        running_loss / total,
        correct / total
    )


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    use_amp
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    for images, labels in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = images.to(
            device, non_blocking=True
        )

        labels = labels.to(
            device, non_blocking=True
        )

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            outputs = model(images)

            loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        running_loss += loss.item() * labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        running_loss / total,
        correct / total,
        macro_f1
    )


def plot_history(history, output_dir):

    df = pd.DataFrame(history)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5)
    )

    # Loss
    axes[0].plot(
        df["epoch"],
        df["train_loss"],
        label="Training"
    )

    axes[0].plot(
        df["epoch"],
        df["val_loss"],
        label="Validation"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # Accuracy
    axes[1].plot(
        df["epoch"],
        df["train_accuracy"] * 100,
        label="Training"
    )

    axes[1].plot(
        df["epoch"],
        df["val_accuracy"] * 100,
        label="Validation"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    # Macro F1
    axes[2].plot(
        df["epoch"],
        df["val_f1"],
        label="Validation Macro F1"
    )

    axes[2].set_title("Macro F1 Score")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_dir / "training_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default="baseline_cnn"
    )

    parser.add_argument(
        "--bands",
        choices=list(BAND_CONFIGS.keys()),
        default="all"
    )

    parser.add_argument(
        "--epochs", type=int, default=30
    )

    parser.add_argument(
        "--batch-size", type=int, default=64
    )

    parser.add_argument(
        "--lr", type=float, default=0.001
    )

    parser.add_argument(
        "--workers", type=int, default=4
    )

    parser.add_argument(
        "--patience", type=int, default=7
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--run-name", type=str, default=None
    )

    args = parser.parse_args()

    set_seed(args.seed)
    print("Random seed:", args.seed, flush=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    use_amp = device.type == "cuda"

    experiment_name = (
        args.run_name
        or f"{args.architecture}_{args.bands}"
    )

    output_dir = (
        ROOT / "results" / experiment_name
    )

    model_dir = (
        ROOT / "models" / experiment_name
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    model_dir.mkdir(
        parents=True, exist_ok=True
    )

    in_channels = get_input_channels(args.bands)

    train_loader, val_loader, _ = get_dataloaders(
        bands=args.bands,
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=args.seed
    )

    model = build_model(
        architecture=args.architecture,
        in_channels=in_channels,
        num_classes=10
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    print("\n--- Training Configuration ---")

    print("Experiment:", experiment_name)
    print("Architecture:", args.architecture)
    
    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print("Device:", device)
    print("Bands:", args.bands)
    print("Input channels:", in_channels)
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("Learning rate:", args.lr)
    print("Mixed precision:", use_amp)

    if use_amp:
        print("GPU:", torch.cuda.get_device_name(0))

    history = []

    best_f1 = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    training_start = time.time()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.time()

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp
        )

        val_loss, val_acc, val_f1 = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp
        )

        scheduler.step(val_f1)

        elapsed = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_f1": val_f1,
            "learning_rate": current_lr,
            "epoch_time": elapsed
        })

        pd.DataFrame(history).to_csv(
            output_dir / "history.csv",
            index=False
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}%"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"Macro F1: {val_f1:.4f}"
        )

        print(
            f"LR: {current_lr:.6f} | "
            f"Time: {elapsed:.2f}s"
        )

        if val_f1 > best_f1:

            best_f1 = val_f1
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "architecture": args.architecture,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "bands": args.bands,
                "band_indices": BAND_CONFIGS[args.bands],
                "in_channels": in_channels,
                "num_classes": 10,
                "val_accuracy": val_acc,
                "val_f1": val_f1,
                "config": vars(args)
            }, model_dir / "best_model.pth")

            print("Best model saved.")

        else:

            epochs_without_improvement += 1

            print(
                "Early stopping counter:",
                epochs_without_improvement,
                "/",
                args.patience
            )

        plot_history(history, output_dir)

        if epochs_without_improvement >= args.patience:

            print("\nEarly stopping triggered.")

            break

    total_time = time.time() - training_start

    print("\n--- Training Completed ---")

    print("Best epoch:", best_epoch)
    print("Best validation Macro F1:", best_f1)

    print(
        f"Total training time: "
        f"{total_time / 60:.2f} minutes"
    )

    print(
        "Model saved at:",
        model_dir / "best_model.pth"
    )

    print("Results saved at:", output_dir)


if __name__ == "__main__":
    main()