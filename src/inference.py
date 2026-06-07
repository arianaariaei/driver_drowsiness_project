from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .common import choose_device, load_checkpoint
from .dataset import make_eval_transform
from .model import EyeStateCNN


@dataclass(frozen=True)
class EyePrediction:
    label: str
    confidence: float
    closed_probability: float


class EyeStateClassifier:
    """Load the trained CNN and classify eye crops."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.device = choose_device()
        checkpoint = load_checkpoint(checkpoint_path, self.device)

        self.class_to_idx = checkpoint.get("class_to_idx", {"closed": 0, "open": 1})
        if "closed" not in self.class_to_idx:
            raise ValueError("The checkpoint must contain a 'closed' class.")

        self.idx_to_class = {index: name for name, index in self.class_to_idx.items()}
        self.image_size = int(checkpoint.get("image_size", 64))
        self.transform = make_eval_transform(self.image_size)

        self.model = EyeStateCNN(num_classes=len(self.class_to_idx))
        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            raise ValueError("The checkpoint is missing model_state_dict.")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, crop_bgr: np.ndarray) -> EyePrediction:
        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError("Eye crop is empty.")

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_idx = int(probabilities.argmax().item())

        closed_idx = int(self.class_to_idx["closed"])
        return EyePrediction(
            label=self.idx_to_class[predicted_idx],
            confidence=float(probabilities[predicted_idx].item()),
            closed_probability=float(probabilities[closed_idx].item()),
        )
