"""Spline-based 3D OCTA volume densification and STD en-face projection."""

import numpy as np
from scipy.interpolate import make_interp_spline


def densify_volume_spline(
    volume: np.ndarray,
    target_slices: int = 601,
    order: int = 5,
) -> np.ndarray:
    """Densify a sparse B-scan stack along the y-axis using B-spline interpolation.

    Matches Section 2.3 of Janani et al. (Discover Medicine, 2026):
    resamples (N_y, H, W) -> (target_slices, H, W) using 5th-order spline interpolation
    along axis 0 (e.g., 304 -> 601 slices for isotropic x-y voxel spacing).
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume (N_y, H, W), got shape {volume.shape}")
    n_y = volume.shape[0]
    if n_y <= order:
        raise ValueError(f"Need more slices ({n_y}) than spline order ({order})")

    y_orig = np.arange(n_y, dtype=np.float64)
    y_new = np.linspace(0.0, float(n_y - 1), target_slices)

    spline = make_interp_spline(y_orig, volume.astype(np.float32), k=order, axis=0)
    dense = spline(y_new)
    return np.clip(dense, 0, 255).astype(np.uint8)


def project_en_face_std(volume: np.ndarray) -> np.ndarray:
    """Project a 3D volume (Y, Z, X) into a 2D en-face image via depth-wise STD.

    Matches Section 2.3: standard deviation along the depth axis (z) or slice axis
    producing a normalized uint8 en-face map that enhances capillary contrast.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume (Y, Z, X), got shape {volume.shape}")
    # Standard deviation across depth (z-axis = axis 1) yields (Y, X) en-face projection
    std_map = np.std(volume.astype(np.float32), axis=1)
    max_val = float(std_map.max())
    if max_val > 0.0:
        std_map = (std_map / max_val) * 255.0
    return np.clip(std_map, 0, 255).astype(np.uint8)
