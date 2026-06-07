from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the MediaPipe Face Landmarker bundle.")
    parser.add_argument(
        "--output",
        default="assets/face_landmarker.task",
        help="Destination file path.",
    )
    args = parser.parse_args()

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Model already exists: {destination}")
        return

    print("Downloading MediaPipe Face Landmarker model...")
    urlretrieve(MODEL_URL, destination)
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
