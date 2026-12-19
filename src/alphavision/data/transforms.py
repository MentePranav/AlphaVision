"""Deterministic and train-only augmented transforms for 28x28 letter tensors."""

from __future__ import annotations

import cv2
import numpy as np
import torch


class EvalLetterTransform:
    """Deterministic float scaling and standardization shared across val/test/inference."""

    def __init__(self, norm_mean: float, norm_std: float) -> None:
        if norm_std <= 0.0:
            raise ValueError(f"norm_std must be positive, got {norm_std}.")
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim == 3 and arr.shape[0] != 1:
            raise ValueError(f"Expected single-channel (28, 28) or (1, 28, 28), got {arr.shape}.")

        if arr.max() > 1.0:
            arr = arr / 255.0

        normalized = (arr - self.norm_mean) / self.norm_std
        return torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32))


class TrainLetterAugmentation:
    """Realistic handwriting augmentations applied strictly to the training split.

    Simulates variations in stroke thickness, slant, scale, rotation, offset,
    and minor contrast/noise differences while avoiding label-flipping transforms.
    """

    def __init__(self, norm_mean: float, norm_std: float, seed: int = 42) -> None:
        self.eval_transform = EvalLetterTransform(norm_mean=norm_mean, norm_std=norm_std)
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        img = np.asarray(image, dtype=np.uint8)
        h, w = img.shape[:2]

        # 1. Mild affine jitter: small rotation (±12°), scale (0.86-1.12), shift (±2 px)
        angle = float(self.rng.uniform(-12.0, 12.0))
        scale = float(self.rng.uniform(0.86, 1.12))
        tx = float(self.rng.uniform(-2.0, 2.0))
        ty = float(self.rng.uniform(-2.0, 2.0))
        shear_x = float(self.rng.uniform(-0.10, 0.10))

        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
        rot_mat[0, 1] += shear_x
        rot_mat[0, 2] += tx
        rot_mat[1, 2] += ty

        augmented = cv2.warpAffine(
            img,
            rot_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # 2. Stroke thickness variation (dilation or mild erosion)
        morph_roll = float(self.rng.random())
        if morph_roll < 0.18:
            kernel = np.ones((2, 2), dtype=np.uint8)
            augmented = cv2.dilate(augmented, kernel, iterations=1)
        elif morph_roll < 0.30:
            kernel = np.ones((2, 2), dtype=np.uint8)
            augmented = cv2.erode(augmented, kernel, iterations=1)

        # 3. Contrast scaling & light noise
        out = augmented.astype(np.float32) / 255.0
        if float(self.rng.random()) < 0.35:
            contrast = float(self.rng.uniform(0.82, 1.15))
            out = np.clip(out * contrast, 0.0, 1.0)
        if float(self.rng.random()) < 0.25:
            noise_std = float(self.rng.uniform(0.01, 0.04))
            out = np.clip(out + self.rng.normal(0.0, noise_std, size=out.shape).astype(np.float32), 0.0, 1.0)

        return self.eval_transform(out)
