from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackerResult:
    smoothed_closed_probability: float | None
    closed_duration_seconds: float
    progress: float
    is_drowsy: bool
    alert_started: bool


class DrowsinessTracker:
    """
    این کلاس بررسی می‌کند چشم‌ها چند ثانیه پشت سر هم بسته بوده‌اند.
    """

    def __init__(
        self,
        close_threshold: float = 0.45,
        alert_after_seconds: float = 1.0,
        ema_alpha: float = 0.7,
    ) -> None:
        self.close_threshold = close_threshold
        self.alert_after_seconds = alert_after_seconds
        self.ema_alpha = ema_alpha

        self.closed_since: float | None = None
        self.smoothed_probability: float | None = None
        self.is_drowsy = False

    def reset(self) -> TrackerResult:
        self.closed_since = None
        self.smoothed_probability = None
        self.is_drowsy = False

        return TrackerResult(
            smoothed_closed_probability=None,
            closed_duration_seconds=0.0,
            progress=0.0,
            is_drowsy=False,
            alert_started=False,
        )

    def update(
        self,
        closed_probability: float | None,
        timestamp_seconds: float,
    ) -> TrackerResult:
        previous_drowsy = self.is_drowsy

        if closed_probability is None:
            return self.reset()

        closed_probability = max(0.0, min(1.0, float(closed_probability)))

        if self.smoothed_probability is None:
            self.smoothed_probability = closed_probability
        else:
            self.smoothed_probability = (
                self.ema_alpha * closed_probability
                + (1.0 - self.ema_alpha) * self.smoothed_probability
            )

        eye_is_closed = self.smoothed_probability >= self.close_threshold


        if eye_is_closed:

            if self.closed_since is None:
                self.closed_since = timestamp_seconds

            closed_duration = timestamp_seconds - self.closed_since

        else:
            self.closed_since = None
            closed_duration = 0.0

        self.is_drowsy = closed_duration >= self.alert_after_seconds
        alert_started = self.is_drowsy and not previous_drowsy

        progress = closed_duration / self.alert_after_seconds
        progress = max(0.0, min(1.0, progress))

        return TrackerResult(
            smoothed_closed_probability=self.smoothed_probability,
            closed_duration_seconds=closed_duration,
            progress=progress,
            is_drowsy=self.is_drowsy,
            alert_started=alert_started,
        )