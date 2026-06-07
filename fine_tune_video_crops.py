from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from src.common import choose_device, load_checkpoint, seed_everything
from src.dataset import IMAGE_SIZE, build_image_folder, build_loader
from src.model import EyeStateCNN


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/video_crops")
    parser.add_argument("--checkpoint", default="models/best_eye_state_cnn.pth")
    parser.add_argument("--output", default="models/best_eye_state_cnn_finetuned.pth")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = choose_device()

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists():
        raise FileNotFoundError(f"Train folder not found: {train_dir}")

    if not val_dir.exists():
        raise FileNotFoundError(f"Validation folder not found: {val_dir}")

    train_dataset = build_image_folder(train_dir, train=True, image_size=IMAGE_SIZE)
    val_dataset = build_image_folder(val_dir, train=False, image_size=IMAGE_SIZE)

    print("Class mapping:", train_dataset.class_to_idx)
    print("Train images:", len(train_dataset))
    print("Val images:", len(val_dataset))

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("Train and validation class mappings do not match.")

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

    checkpoint = load_checkpoint(args.checkpoint, device)

    model = EyeStateCNN(num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            new_checkpoint = {
                "architecture": "EyeStateCNN",
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "image_size": IMAGE_SIZE,
                "source_checkpoint": args.checkpoint,
                "fine_tuned_on": args.data_dir,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }

            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(new_checkpoint, output_path)

            print("Saved:", output_path)

    print("Fine-tuning finished.")
    print("Best val loss:", best_val_loss)
    print("Output checkpoint:", args.output)


if __name__ == "__main__":
    main()