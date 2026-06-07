from __future__ import annotations

import torch

from src.model import EyeStateCNN
from src.tracker import DrowsinessTracker


def main() -> None:
    model = EyeStateCNN(num_classes=2)
    dummy = torch.randn(4, 1, 64, 64)
    output = model(dummy)
    assert output.shape == (4, 2), output.shape

    tracker = DrowsinessTracker(
        close_threshold=0.65,
        alert_after_seconds=1.0,
        ema_alpha=1.0,
    )
    tracker.update(0.9, 0.0)
    result = tracker.update(0.9, 1.1)
    assert result.is_drowsy
    assert result.alert_started

    result = tracker.update(0.1, 1.2)
    assert not result.is_drowsy

    print("Smoke test passed.")


if __name__ == "__main__":
    main()
