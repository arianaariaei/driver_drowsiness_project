from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.common import choose_device, seed_everything
from src.dataset import IMAGE_SIZE, MEAN, STD, build_image_folder, build_loader
from src.model import EyeStateCNN


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, leave=False)
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += batch_size

        progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / total, correct / total


def save_history_plots(history, output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["train_loss"] for row in history], label="train")
    plt.plot(epochs, [row["val_loss"] for row in history], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["train_accuracy"] for row in history], label="train")
    plt.plot(epochs, [row["val_accuracy"] for row in history], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and validation accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the eye-state CNN.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = choose_device()
    print(f"Device: {device}")

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Expected train and val folders. Run prepare_mrl_dataset.py first."
        )

    train_dataset = build_image_folder(train_dir, train=True, image_size=IMAGE_SIZE)
    val_dataset = build_image_folder(val_dir, train=False, image_size=IMAGE_SIZE)

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("Train and validation class mappings do not match.")
    if set(train_dataset.class_to_idx) != {"closed", "open"}:
        raise ValueError(
            f"Expected classes closed and open, got: {train_dataset.class_to_idx}"
        )

    print(f"Classes: {train_dataset.class_to_idx}")
    print(f"Train images: {len(train_dataset):,}")
    print(f"Validation images: {len(val_dataset):,}")
    print(f"Train class counts: {Counter(train_dataset.targets)}")

    train_loader = build_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = build_loader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = EyeStateCNN(num_classes=len(train_dataset.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_eye_state_cnn.pth"

    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    started_at = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )

        scheduler.step(val_loss)
        learning_rate = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": learning_rate,
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_accuracy:.4f} | "
            f"lr={learning_rate:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0

            checkpoint = {
                "architecture": "EyeStateCNN",
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "image_size": IMAGE_SIZE,
                "mean": list(MEAN),
                "std": list(STD),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "seed": args.seed,
            }
            torch.save(checkpoint, checkpoint_path)
            print(f"  Saved improved checkpoint: {checkpoint_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping activated.")
                break

    output_dir.mkdir(parents=True, exist_ok=True)
    history_csv = output_dir / "training_history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "checkpoint": str(checkpoint_path),
                "training_seconds": time.time() - started_at,
                "history": history,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    save_history_plots(history, output_dir)

    print("\nTraining finished.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
