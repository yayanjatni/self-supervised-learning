"""
SimCLR-style augmentation pipeline for self-supervised learning.

Produces two correlated views of the same image using:
- RandomResizedCrop
- RandomColorJitter
- RandomGrayscale
- GaussianBlur
- Solarization (optional)
"""

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
from PIL import ImageFilter, ImageOps
import numpy as np


class GaussianBlur:
    """Gaussian blur augmentation with random sigma."""

    def __init__(self, sigma_min: float = 0.1, sigma_max: float = 2.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, img):
        sigma = random.uniform(self.sigma_min, self.sigma_max)
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))


class Solarization:
    """Solarization augmentation (invert pixels above threshold)."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def __call__(self, img):
        return ImageOps.solarize(img, threshold=int(self.threshold * 255))


class SimCLRAugmentation:
    """SimCLR-style augmentation that produces two correlated views.

    Args:
        size: Output image size (int or tuple)
        s: Color jitter strength scaling factor
        blur: Whether to apply GaussianBlur
        solarization: Whether to apply Solarization (used in BYOL/SimCLR v2)
    """

    def __init__(self, size: int = 224, s: float = 1.0,
                 blur: bool = True, solarization: bool = False):
        self.size = size

        # Color jitter
        color_jitter = T.ColorJitter(
            brightness=0.8 * s,
            contrast=0.8 * s,
            saturation=0.8 * s,
            hue=0.2 * s,
        )

        # Pipeline
        transforms = [
            T.RandomResizedCrop(size, scale=(0.08, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
        ]

        if blur:
            transforms.append(T.RandomApply([GaussianBlur()], p=0.5))

        if solarization:
            transforms.append(T.RandomApply([Solarization(threshold=0.5)], p=0.1))

        transforms.append(T.ToTensor())
        transforms.append(T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ))

        self.transform = T.Compose(transforms)

    def __call__(self, x):
        """Return two augmented views of the same image."""
        return self.transform(x), self.transform(x)


class EvalAugmentation:
    """Standard evaluation augmentation (center crop + normalize)."""

    def __init__(self, size: int = 224):
        self.transform = T.Compose([
            T.Resize(int(size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def __call__(self, x):
        return self.transform(x)
