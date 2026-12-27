"""Dataset preprocessing and loading for 224x224 grayscale ovarian ultrasound images."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = [
    "complex_cyst",
    "dominant_follicle",
    "healthy",
    "poly_cyst",
    "simple_cyst",
]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}


def preprocess_ultrasound_2d(img: Image.Image, target_size: int = 224) -> torch.Tensor:
    """Convert PIL image to aspect-preserving 224x224 grayscale tensor in [0, 1] with zero padding."""
    gray = img.convert("L")
    w, h = gray.size
    if w == 0 or h == 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    scale = float(target_size) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_w, new_h) != (w, h):
        gray = gray.resize((new_w, new_h), Image.Resampling.BILINEAR)

    arr = np.asarray(gray, dtype=np.uint8)
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    y0 = (target_size - new_h) // 2
    x0 = (target_size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = arr
    return torch.from_numpy(canvas).unsqueeze(0).float() / 255.0


class UltrasoundTensorDataset(Dataset):
    """In-memory 2D ultrasound dataset returning (x, y, image_id, family_id)."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: Sequence[int],
        image_ids: Sequence[str],
        family_ids: Sequence[str],
    ) -> None:
        if images.dtype == torch.uint8:
            self.images = images.float() / 255.0
        else:
            self.images = images.float()
        self.labels = torch.tensor(list(labels), dtype=torch.long)
        self.image_ids = list(image_ids)
        self.family_ids = list(family_ids)

    def __len__(self) -> int:
        return int(self.images.size(0))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        return self.images[idx], self.labels[idx], self.image_ids[idx], self.family_ids[idx]

