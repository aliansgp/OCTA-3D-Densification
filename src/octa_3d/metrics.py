"""Evaluation metrics for 2D en-face overlap and 2D/3D vessel density."""

import numpy as np


def compute_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Dice similarity coefficient (Eq. 1)."""
    a = mask_a > 0
    b = mask_b > 0
    denom = int(a.sum() + b.sum())
    if denom == 0:
        return 1.0
    intersection = int(np.logical_and(a, b).sum())
    return (2.0 * intersection) / denom


def compute_jaccard(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Jaccard index (IoU)."""
    a = mask_a > 0
    b = mask_b > 0
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    intersection = int(np.logical_and(a, b).sum())
    return intersection / union


def compute_2d_density(binary_en_face: np.ndarray) -> float:
    """Compute 2D vessel density as fraction of foreground pixels (Eq. 2)."""
    return float((binary_en_face > 0).mean())


def compute_3d_density(binary_volume: np.ndarray) -> float:
    """Compute 3D volumetric vessel density as fraction of foreground voxels (Eq. 3)."""
    return float((binary_volume > 0).mean())
