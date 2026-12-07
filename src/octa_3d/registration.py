"""ECC-based image registration and CLAHE/Otsu en-face binarization."""

from typing import Tuple

import cv2
import numpy as np


def binarize_en_face(gray: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE contrast enhancement followed by Otsu thresholding."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray.astype(np.uint8))
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def register_ecc(
    fixed: np.ndarray,
    moving: np.ndarray,
    motion_type: int = cv2.MOTION_AFFINE,
    max_iter: int = 5000,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align moving en-face image to fixed gold-standard using Enhanced Correlation Coefficient.

    Matches Section 2.4 of Janani et al. (Discover Medicine, 2026):
    affine ECC optimization with up to 5000 iterations and 1e-6 convergence.
    """
    if moving.shape != fixed.shape:
        moving = cv2.resize(moving, (fixed.shape[1], fixed.shape[0]), interpolation=cv2.INTER_LINEAR)

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)

    fixed_f = fixed.astype(np.float32)
    moving_f = moving.astype(np.float32)

    try:
        _, warp_matrix = cv2.findTransformECC(fixed_f, moving_f, warp_matrix, motion_type, criteria)
    except cv2.error:
        # Fallback to translation if affine ECC fails to converge on sparse/synthetic inputs
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        _, warp_matrix = cv2.findTransformECC(
            fixed_f, moving_f, warp_matrix, cv2.MOTION_TRANSLATION, criteria
        )

    aligned = cv2.warpAffine(
        moving,
        warp_matrix,
        (fixed.shape[1], fixed.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
    )
    return aligned, warp_matrix
