"""
data/transforms.py
------------------
Single Responsibility: every image transformation lives here.
"""

import random
from dataclasses import dataclass

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


@dataclass
class TransformConfig:
    image_size: int = 416
    horizontal_flip: bool = True
    vertical_flip: bool = False
    random_rotation: float = 10.0
    brightness_delta: float = 0.2
    contrast_delta: float = 0.2


class TrainTransform:
    """Random augmentations suitable for training."""

    def __init__(self, transform_config: TransformConfig):
        self.transform_config = transform_config

    def __call__(
        self,
        image: Image.Image,
        boxes: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        cfg = self.transform_config
        image = TF.resize(image, [cfg.image_size, cfg.image_size])

        if cfg.horizontal_flip and random.random() > 0.5:
            image = TF.hflip(image)
            if len(boxes):
                boxes[:, 0] = 1.0 - boxes[:, 0]

        if cfg.vertical_flip and random.random() > 0.5:
            image = TF.vflip(image)
            if len(boxes):
                boxes[:, 1] = 1.0 - boxes[:, 1]

        if cfg.random_rotation > 0:
            angle = random.uniform(-cfg.random_rotation, cfg.random_rotation)
            image = TF.rotate(image, angle)
            # Boxes not adjusted for small rotations (acceptable error < 10 deg)

        brightness_factor = 1.0 + random.uniform(-cfg.brightness_delta, cfg.brightness_delta)
        contrast_factor   = 1.0 + random.uniform(-cfg.contrast_delta, cfg.contrast_delta)
        image = TF.adjust_brightness(image, brightness_factor)
        image = TF.adjust_contrast(image, contrast_factor)

        tensor = TF.to_tensor(image)
        return tensor, boxes


class ValTransform:
    """Deterministic transform for validation and test sets."""

    def __init__(self, image_size: int = 416):
        self.image_size = image_size

    def __call__(
        self,
        image: Image.Image,
        boxes: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        image = TF.resize(image, [self.image_size, self.image_size])
        tensor = TF.to_tensor(image)
        return tensor, boxes
