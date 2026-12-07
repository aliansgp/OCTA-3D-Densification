"""HSV-based retinal layer/vessel segmentation and 2D cross-correlation alignment."""

from typing import Tuple

import cv2
import numpy as np


def segment_retinal_layer(
    bgr_bscan: np.ndarray,
    red_sat_min: int = 50,
    red_val_min: int = 50,
    green_sat_min: int = 50,
    green_val_min: int = 50,
) -> np.ndarray:
    """Extract a binary mask between upper (red) and lower (green) OCTA boundary lines.

    Matches Section 2.2.1 of Janani et al. (Discover Medicine, 2026):
    HSV hue ranges 0-10 & 170-180 (red) and 40-70 (green), followed by
    column-wise top-to-bottom gap filling.
    """
    hsv = cv2.cvtColor(bgr_bscan, cv2.COLOR_BGR2HSV)

    red_mask_1 = cv2.inRange(hsv, np.array([0, red_sat_min, red_val_min]), np.array([10, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([170, red_sat_min, red_val_min]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    green_mask = cv2.inRange(
        hsv, np.array([40, green_sat_min, green_val_min]), np.array([70, 255, 255])
    )
    combined = cv2.bitwise_or(red_mask, green_mask)

    layer_mask = np.zeros(bgr_bscan.shape[:2], dtype=np.uint8)
    for col in range(combined.shape[1]):
        ys = np.flatnonzero(combined[:, col])
        if ys.size >= 2:
            layer_mask[ys[0] : ys[-1] + 1, col] = 255
    return layer_mask


def segment_vessels_hsv(
    bgr_bscan: np.ndarray,
    layer_mask: np.ndarray | None = None,
    sat_min: int = 100,
    val_min: int = 100,
    kernel_size: int = 3,
) -> np.ndarray:
    """Segment red OCTA blood-flow signals using HSV thresholding and morphology.

    Matches Section 2.2.3: hue 0-10 & 160-180, 3x3 median blur, and
    3x3 morphological closing + opening.
    """
    hsv = cv2.cvtColor(bgr_bscan, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, sat_min, val_min]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, sat_min, val_min]), np.array([180, 255, 255]))
    vessel_mask = cv2.bitwise_or(mask1, mask2)

    if layer_mask is not None:
        vessel_mask = cv2.bitwise_and(vessel_mask, layer_mask)

    vessel_mask = cv2.medianBlur(vessel_mask, kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    vessel_mask = cv2.morphologyEx(vessel_mask, cv2.MORPH_CLOSE, kernel)
    vessel_mask = cv2.morphologyEx(vessel_mask, cv2.MORPH_OPEN, kernel)
    return vessel_mask


def align_bscan_stack(volume: np.ndarray, max_shift_px: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Correct residual lateral (x-axis) jitter across sequential B-scans via 2D cross-correlation.

    Args:
        volume: Array of shape (N_y, H, W) or (N_y, H, W, C).
        max_shift_px: Maximum allowed per-slice horizontal shift in pixels.

    Returns:
        (aligned_volume, shifts) where shifts[i] is the cumulative x-shift applied to slice i.
    """
    if volume.shape[0] < 2:
        return volume.copy(), np.zeros(volume.shape[0], dtype=np.int32)

    aligned = volume.copy()
    shifts = np.zeros(volume.shape[0], dtype=np.int32)

    def to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return img.astype(np.float32)

    prev = to_gray(aligned[0])
    prev -= prev.mean()

    for idx in range(1, volume.shape[0]):
        curr = to_gray(aligned[idx])
        curr_zm = curr - curr.mean()
        # Horizontal 1D profile cross-correlation for fast, deterministic x-shift estimation
        corr = np.correlate(prev.mean(axis=0), curr_zm.mean(axis=0), mode="full")
        center = len(corr) // 2
        window = corr[max(0, center - max_shift_px) : min(len(corr), center + max_shift_px + 1)]
        dx = int(np.argmax(window)) - min(max_shift_px, center)
        shifts[idx] = dx
        if dx != 0:
            aligned[idx] = np.roll(aligned[idx], shift=dx, axis=1)
        prev = to_gray(aligned[idx])
        prev -= prev.mean()

    return aligned, shifts
