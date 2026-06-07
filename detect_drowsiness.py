from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.eye_utils import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    crop_eye,
    draw_box,
    face_box,
)
from src.inference import EyeStateClassifier
from src.tracker import DrowsinessTracker


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def beep() -> None:
    """Portable best-effort alert sound without an extra dependency."""
    if platform.system() == "Windows":
        try:
            import winsound
            winsound.Beep(1200, 300)
            return
        except Exception:
            pass
    print("\a", end="", flush=True)


def create_writer(output_path: str, fps: float, width: int, height: int):
    if not output_path:
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {path}")
    return writer


def draw_text(frame, text, origin, color, scale=0.65, thickness=2) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_progress_bar(frame, progress: float, origin=(20, 115), size=(250, 18)) -> None:
    x, y = origin
    width, height = size
    cv2.rectangle(frame, (x, y), (x + width, y + height), (220, 220, 220), 1)
    cv2.rectangle(
        frame,
        (x, y),
        (x + int(width * max(0.0, min(progress, 1.0))), y + height),
        (0, 165, 255),
        -1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect driver drowsiness from a video file or webcam."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index such as 0, or path to an input video.",
    )
    parser.add_argument(
        "--checkpoint",
        default="models/best_eye_state_cnn.pth",
        help="Trained eye-state CNN checkpoint.",
    )
    parser.add_argument(
        "--face-model",
        default="assets/face_landmarker.task",
        help="MediaPipe Face Landmarker task bundle.",
    )
    parser.add_argument(
        "--output",
        default="outputs/processed_video.mp4",
        help="Output video path. Use an empty string to disable video saving.",
    )
    parser.add_argument(
        "--events-csv",
        default="outputs/drowsiness_events.csv",
        help="CSV log path for warning onsets.",
    )
    parser.add_argument(
        "--save-eye-crops",
        default="",
        help="Folder to save eye crops for debugging and fine-tuning.",
    )
    parser.add_argument("--close-threshold", type=float, default=0.65)
    parser.add_argument("--alert-after", type=float, default=1.5)
    parser.add_argument("--ema-alpha", type=float, default=0.45)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    face_model_path = Path(args.face_model)
    if not face_model_path.exists():
        raise FileNotFoundError(
            f"MediaPipe Face Landmarker model not found: {face_model_path}. "
            "Run python download_face_landmarker.py first."
        )

    classifier = EyeStateClassifier(args.checkpoint)
    tracker = DrowsinessTracker(
        close_threshold=args.close_threshold,
        alert_after_seconds=args.alert_after,
        ema_alpha=args.ema_alpha,
    )

    source = parse_source(args.source)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = create_writer(args.output, fps, width, height)

    events_path = Path(args.events_csv)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not events_path.exists() or events_path.stat().st_size == 0
    events_file = events_path.open("a", newline="", encoding="utf-8")
    events_writer = csv.DictWriter(
        events_file,
        fieldnames=[
            "wall_clock",
            "video_timestamp_seconds",
            "closed_probability",
            "closed_duration_seconds",
            "source",
        ],
    )
    if write_header:
        events_writer.writeheader()

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(face_model_path)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    frame_index = 0
    last_beep_time = 0.0
    start_time = time.monotonic()

    print("Press q to stop the video window.")
    try:
        with FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                timestamp_seconds = time.monotonic() - start_time
                timestamp_ms = int(round(timestamp_seconds * 1000.0))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                left_prediction = None
                right_prediction = None
                tracker_result = None
                status = "NO FACE"
                status_color = (0, 165, 255)

                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    detected_face_box = face_box(landmarks, frame.shape)
                    draw_box(frame, detected_face_box, (255, 180, 0), 2)

                    left_eye = crop_eye(frame, landmarks, LEFT_EYE_INDICES)
                    right_eye = crop_eye(frame, landmarks, RIGHT_EYE_INDICES)

                    probabilities = []
                    if left_eye is not None:
                        if args.save_eye_crops:
                            crop_dir = Path(args.save_eye_crops)
                            crop_dir.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(crop_dir / f"{frame_index:06d}_left.jpg"), left_eye.image)

                        left_prediction = classifier.predict(left_eye.image)
                        probabilities.append(left_prediction.closed_probability)
                        draw_box(frame, left_eye.box, (0, 255, 255), 2)

                    if right_eye is not None:
                        if args.save_eye_crops:
                            crop_dir = Path(args.save_eye_crops)
                            crop_dir.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(crop_dir / f"{frame_index:06d}_right.jpg"), right_eye.image)

                        right_prediction = classifier.predict(right_eye.image)
                        probabilities.append(right_prediction.closed_probability)
                        draw_box(frame, right_eye.box, (0, 255, 255), 2)
                    

                    if probabilities:
                        mean_closed_probability = float(np.mean(probabilities))


                        tracker_result = tracker.update(
                            mean_closed_probability,
                            timestamp_seconds,
                        )
                        
                        status = "DROWSY" if tracker_result.is_drowsy else "ALERT"
                        status_color = (0, 0, 255) if tracker_result.is_drowsy else (0, 200, 0)
                    else:
                        status = "EYES NOT FOUND"
                if tracker_result is None:
                    tracker_result = tracker.reset()
                if tracker_result.alert_started:
                    row = {
                        "wall_clock": datetime.now().isoformat(timespec="seconds"),
                        "video_timestamp_seconds": f"{timestamp_seconds:.3f}",
                        "closed_probability": (
                            f"{tracker_result.smoothed_closed_probability:.4f}"
                            if tracker_result.smoothed_closed_probability is not None
                            else ""
                        ),
                        "closed_duration_seconds": f"{tracker_result.closed_duration_seconds:.3f}",
                        "source": str(args.source),
                    }
                    events_writer.writerow(row)
                    events_file.flush()

                if tracker_result.is_drowsy and time.monotonic() - last_beep_time >= 1.0:
                    beep()
                    last_beep_time = time.monotonic()

                draw_text(frame, f"Status: {status}", (20, 35), status_color, scale=0.85)
                probability_text = (
                    f"Closed probability: {tracker_result.smoothed_closed_probability:.2f}"
                    if tracker_result.smoothed_closed_probability is not None
                    else "Closed probability: --"
                )
                draw_text(frame, probability_text, (20, 70), (255, 255, 255))
                draw_text(
                    frame,
                    f"Closed duration: {tracker_result.closed_duration_seconds:.2f}s",
                    (20, 100),
                    (255, 255, 255),
                )
                draw_progress_bar(frame, tracker_result.progress)

                if left_prediction is not None:
                    draw_text(
                        frame,
                        f"L: {left_prediction.label} ({left_prediction.confidence:.2f})",
                        (20, height - 55),
                        (255, 255, 255),
                        scale=0.55,
                    )
                if right_prediction is not None:
                    draw_text(
                        frame,
                        f"R: {right_prediction.label} ({right_prediction.confidence:.2f})",
                        (20, height - 25),
                        (255, 255, 255),
                        scale=0.55,
                    )

                if tracker_result.is_drowsy:
                    draw_text(
                        frame,
                        "WARNING: WAKE UP!",
                        (max(20, width // 2 - 190), 60),
                        (0, 0, 255),
                        scale=1.0,
                        thickness=3,
                    )

                if writer is not None:
                    writer.write(frame)

                if not args.no_display:
                    cv2.imshow("Driver Drowsiness Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_index += 1

    finally:
        capture.release()
        if writer is not None:
            writer.release()
        events_file.close()
        cv2.destroyAllWindows()

    print(f"Processed frames: {frame_index:,}")
    if args.output:
        print(f"Saved processed video: {args.output}")
    print(f"Saved event log: {args.events_csv}")


if __name__ == "__main__":
    main()
