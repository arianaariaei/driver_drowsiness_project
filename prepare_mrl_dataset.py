from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class MRLRecord:
    source_path: Path
    subject_id: str
    eye_state: str

    @property
    def label(self) -> str:
        return "closed" if self.eye_state == "0" else "open"


def parse_mrl_filename(path: Path) -> MRLRecord | None:
    """
    Parse the original MRL filename format:
    subject_image_gender_glasses_eye-state_reflections_lighting_sensor.png

    Eye state:
      0 -> closed
      1 -> open
    """
    tokens = path.stem.split("_")
    if len(tokens) < 8:
        return None

    subject_id = tokens[0]
    eye_state = tokens[4]
    if eye_state not in {"0", "1"}:
        return None

    return MRLRecord(source_path=path, subject_id=subject_id, eye_state=eye_state)


def discover_records(raw_dir: Path) -> list[MRLRecord]:
    records: list[MRLRecord] = []
    skipped = 0

    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VALID_SUFFIXES:
            continue
        record = parse_mrl_filename(path)
        if record is None:
            skipped += 1
            continue
        records.append(record)

    print(f"Parsed images: {len(records):,}")
    print(f"Skipped files with unrecognized names: {skipped:,}")
    return records


def split_subjects(
    subjects: list[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    subjects = sorted(subjects)
    rng.shuffle(subjects)

    n_subjects = len(subjects)
    if n_subjects < 3:
        raise ValueError("At least 3 subjects are required for a train/val/test split.")

    n_val = max(1, round(n_subjects * val_ratio))
    n_test = max(1, round(n_subjects * (1.0 - train_ratio - val_ratio)))
    n_train = n_subjects - n_val - n_test

    if n_train < 1:
        raise ValueError("Ratios leave no subjects for the training split.")

    assignment: dict[str, str] = {}
    for subject in subjects[:n_train]:
        assignment[subject] = "train"
    for subject in subjects[n_train:n_train + n_val]:
        assignment[subject] = "val"
    for subject in subjects[n_train + n_val:]:
        assignment[subject] = "test"

    return assignment


def copy_record(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "hardlink":
        os.link(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    else:
        raise ValueError(f"Unsupported copy mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the original MRL Eye Dataset for PyTorch ImageFolder."
    )
    parser.add_argument("--raw-dir", required=True, help="Extracted original MRL dataset directory.")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--copy-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="Use hardlink to save disk space when supported.",
    )
    parser.add_argument(
        "--max-per-class-per-split",
        type=int,
        default=0,
        help="Optional cap for quick experiments. Use 0 for all images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory first if it exists.",
    )
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0:
        raise ValueError("train-ratio and val-ratio must be positive.")
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train-ratio + val-ratio must be smaller than 1.")

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)

    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {out_dir}. "
            "Use --overwrite to rebuild it."
        )

    records = discover_records(raw_dir)
    if not records:
        raise RuntimeError("No MRL images were found. Check the extracted directory.")

    subjects = sorted({record.subject_id for record in records})
    print(f"Subjects: {len(subjects)}")

    assignment = split_subjects(
        subjects=subjects,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    grouped: dict[tuple[str, str], list[MRLRecord]] = defaultdict(list)
    for record in records:
        grouped[(assignment[record.subject_id], record.label)].append(record)

    rng = random.Random(args.seed)
    selected_records: list[tuple[str, MRLRecord]] = []

    for (split_name, label), split_records in grouped.items():
        split_records = sorted(split_records, key=lambda record: str(record.source_path))
        rng.shuffle(split_records)

        limit = args.max_per_class_per_split
        if limit > 0:
            split_records = split_records[:limit]

        for record in split_records:
            selected_records.append((split_name, record))

    manifest_rows: list[dict[str, str]] = []
    counts: Counter = Counter()

    for split_name, record in selected_records:
        destination = out_dir / split_name / record.label / record.source_path.name

        if destination.exists():
            destination = (
                out_dir
                / split_name
                / record.label
                / f"{record.subject_id}_{record.source_path.name}"
            )

        copy_record(record.source_path, destination, args.copy_mode)
        counts[(split_name, record.label)] += 1

        manifest_rows.append(
            {
                "split": split_name,
                "label": record.label,
                "subject_id": record.subject_id,
                "source_path": str(record.source_path),
                "destination_path": str(destination),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "label",
                "subject_id",
                "source_path",
                "destination_path",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nPrepared dataset:")
    for split_name in ("train", "val", "test"):
        closed_count = counts[(split_name, "closed")]
        open_count = counts[(split_name, "open")]
        print(
            f"  {split_name:>5}: closed={closed_count:,} | "
            f"open={open_count:,} | total={closed_count + open_count:,}"
        )
    print(f"\nManifest: {manifest_path}")
    print("The split is subject-based to reduce identity leakage.")


if __name__ == "__main__":
    main()
