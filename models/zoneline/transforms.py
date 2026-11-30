"""Letterbox geometry and augmentation. Images are resized so the long side is 896 and padded
to 512 x 896; zone labels use 255 (ignored) for padding, line targets use 0."""
from __future__ import annotations

import albumentations as A
import numpy as np

INPUT_SIZE = (512, 896)
IGNORE = 255
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def zone_train_aug(h: int, w: int) -> list:
    return [
        A.LongestMaxSize(max_size=max(h, w)),
        A.PadIfNeeded(min_height=h, min_width=w, border_mode=0, fill=0, fill_mask=IGNORE),
        A.RandomCrop(height=h, width=w),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.85, 1.15), rotate=(-12, 12),
                 fill=0, fill_mask=IGNORE, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.15),
    ]


def zone_eval_aug(h: int, w: int) -> list:
    return [
        A.LongestMaxSize(max_size=max(h, w)),
        A.PadIfNeeded(min_height=h, min_width=w, border_mode=0, fill=0, fill_mask=IGNORE),
        A.CenterCrop(height=h, width=w),
    ]


def line_train_aug(h: int, w: int) -> list:
    return [
        A.LongestMaxSize(max_size=max(h, w)),
        A.PadIfNeeded(min_height=h, min_width=w, border_mode=0, fill=0, fill_mask=0),
        A.RandomCrop(height=h, width=w),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.85, 1.15), rotate=(-12, 12), p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.4),
        A.GaussianBlur(blur_limit=(3, 5), p=0.15),
    ]


def line_eval_aug(h: int, w: int) -> list:
    return [
        A.LongestMaxSize(max_size=max(h, w)),
        A.PadIfNeeded(min_height=h, min_width=w, border_mode=0, fill=0, fill_mask=0),
        A.CenterCrop(height=h, width=w),
    ]


def normalize(image: np.ndarray) -> np.ndarray:
    """uint8 H x W x 3 -> float32 3 x H x W."""
    x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))
