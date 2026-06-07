from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.common import choose_device, load_checkpoint
from src.dataset import build_image_folder, build_loader
from src.model import EyeStateCNN


def plot_confusion_matrix(matrix, class_names, output_path: Path) -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("Confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_misclassified(samples, output_path: Path) -> None:
    if not samples:
        return

    columns = 4
    rows = int(np.ceil(len(samples) / columns))
    plt.figure(figsize=(12, 3 * rows))

    for index, (image, true_name, predicted_name) in enumerate(samples, start=1):
        image = image.squeeze(0).numpy()
        image = np.clip(image * 0.5 + 0.5, 0.0, 1.0)

        axis = plt.subplot(rows, columns, index)
        axis.imshow(image, cmap="gray")
        axis.set_title(f"true={true_name}\npred={predicted_name}")
        axis.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained eye-state CNN.")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--checkpoint", default="models/best_eye_state_cnn.pth")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = choose_device()
    checkpoint = load_checkpoint(args.checkpoint, device)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {index: name for name, index in class_to_idx.items()}
    class_names = [idx_to_class[index] for index in range(len(idx_to_class))]

    test_dir = Path(args.data_dir) / "test"
    if not test_dir.exists():
        raise FileNotFoundError("Expected test folder. Run prepare_mrl_dataset.py first.")

    dataset = build_image_folder(
        test_dir,
        train=False,
        image_size=int(checkpoint.get("image_size", 64)),
    )
    if dataset.class_to_idx != class_to_idx:
        raise ValueError(
            f"Test class mapping {dataset.class_to_idx} does not match checkpoint {class_to_idx}."
        )

    loader = build_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = EyeStateCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    true_labels = []
    predicted_labels = []
    misclassified_samples = []

    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            predictions = logits.argmax(dim=1).cpu()

            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())

            for image, true_idx, predicted_idx in zip(images, labels, predictions):
                if int(true_idx) != int(predicted_idx) and len(misclassified_samples) < 16:
                    misclassified_samples.append(
                        (
                            image.cpu(),
                            idx_to_class[int(true_idx)],
                            idx_to_class[int(predicted_idx)],
                        )
                    )

    accuracy = accuracy_score(true_labels, predicted_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="binary",
        pos_label=class_to_idx["closed"],
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
    )
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "accuracy": float(accuracy),
        "closed_precision": float(precision),
        "closed_recall": float(recall),
        "closed_f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_images": len(dataset),
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    plot_confusion_matrix(matrix, class_names, output_dir / "confusion_matrix.png")
    plot_misclassified(misclassified_samples, output_dir / "misclassified_samples.png")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nSaved evaluation artifacts to: {output_dir}")


if __name__ == "__main__":
    main()
