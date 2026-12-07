"""Synthetic OCTA B-scan demo (zero clinical/patient data).

Generates a synthetic 3D retinal vessel phantom, subsamples it into a sparse
B-scan stack with simulated Optovue-style red/green layer boundaries and
red blood-flow signals, runs the full 4-stage densification pipeline, and
reports pre- vs. post-interpolation Dice and 2D/3D vessel density metrics.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from octa_3d import (
    align_bscan_stack,
    binarize_en_face,
    compute_2d_density,
    compute_3d_density,
    compute_dice,
    compute_jaccard,
    densify_volume_spline,
    project_en_face_std,
    register_ecc,
    segment_retinal_layer,
    segment_vessels_hsv,
)


def make_synthetic_octa_phantom(
    n_dense_y: int = 128,
    height_z: int = 64,
    width_x: int = 128,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic dense vessel ground-truth volume and sparse BGR B-scan stack."""
    gt_vol = np.zeros((n_dense_y, height_z, width_x), dtype=np.uint8)

    # Branching synthetic retinal capillaries inside z in [16, 48]
    yy = np.linspace(0, n_dense_y - 1, n_dense_y)
    branches = [
        (0.50 * width_x + 18.0 * np.sin(yy / 14.0), 28.0 + 4.0 * np.cos(yy / 18.0)),
        (0.30 * width_x + 10.0 * np.cos(yy / 11.0), 34.0 + 3.0 * np.sin(yy / 15.0)),
        (0.72 * width_x - 12.0 * np.sin(yy / 16.0), 24.0 + 5.0 * np.cos(yy / 12.0)),
    ]
    for y_idx in range(n_dense_y):
        for x_fn, z_fn in branches:
            cx = int(round(x_fn[y_idx]))
            cz = int(round(z_fn[y_idx]))
            cv2.circle(gt_vol[y_idx], (cx, cz), radius=2, color=255, thickness=-1)

    # Subsample along y-axis to simulate sparse acquisition, rendered as BGR B-scans
    sparse_indices = np.arange(0, n_dense_y, stride)
    sparse_bgr = np.zeros((len(sparse_indices), height_z, width_x, 3), dtype=np.uint8)
    # Stationary retinal tissue landmark profile across x so 2D cross-correlation anchors cleanly
    x_profile = (35.0 + 25.0 * np.exp(-((np.arange(width_x) - 0.5 * width_x) / 14.0) ** 2)).astype(
        np.uint8
    )
    for out_i, y_idx in enumerate(sparse_indices):
        frame = np.full((height_z, width_x, 3), 25, dtype=np.uint8)
        frame[15:50, :, :] = x_profile[None, :, None]
        # Upper red boundary (z=12) and lower green boundary (z=52) in BGR
        frame[12:14, :, :] = (0, 0, 230)
        frame[51:53, :, :] = (0, 220, 0)
        # Red blood-flow signal inside retinal layer
        vessel_pixels = gt_vol[y_idx] > 0
        frame[vessel_pixels] = (0, 0, 240)
        sparse_bgr[out_i] = frame

    return gt_vol, sparse_bgr


def main() -> None:
    gt_dense_vol, sparse_bgr = make_synthetic_octa_phantom()
    print(f"Synthetic GT dense volume: {gt_dense_vol.shape}")
    print(f"Synthetic sparse BGR stack: {sparse_bgr.shape}")

    # Stage 1 & 2: Lateral cross-correlation alignment + HSV layer & vessel segmentation
    aligned_bgr, shifts = align_bscan_stack(sparse_bgr)
    segmented_sparse = np.zeros(aligned_bgr.shape[:3], dtype=np.uint8)
    for i in range(aligned_bgr.shape[0]):
        layer_mask = segment_retinal_layer(aligned_bgr[i])
        segmented_sparse[i] = segment_vessels_hsv(aligned_bgr[i], layer_mask=layer_mask)

    # Pre-interpolation baseline (upsampled via nearest-neighbor for shape parity only)
    pre_en_face = project_en_face_std(segmented_sparse)
    gt_en_face = project_en_face_std(gt_dense_vol)
    pre_en_face_resized = cv2.resize(
        pre_en_face, (gt_en_face.shape[1], gt_en_face.shape[0]), interpolation=cv2.INTER_NEAREST
    )

    # Stage 3: 5th-order spline densification along y-axis + STD en-face projection
    dense_recon = densify_volume_spline(
        segmented_sparse, target_slices=gt_dense_vol.shape[0], order=5
    )
    post_en_face = project_en_face_std(dense_recon)

    # Stage 4: Affine ECC registration & evaluation metrics
    aligned_post, _ = register_ecc(gt_en_face, post_en_face)

    bin_gt = binarize_en_face(gt_en_face)
    bin_pre = binarize_en_face(pre_en_face_resized)
    bin_post = binarize_en_face(aligned_post)

    print("\n--- Synthetic Pipeline Evaluation ---")
    print(f"Mean |x-shift| (px): {np.abs(shifts).mean():.3f}")
    print(f"Pre-interp  Dice: {compute_dice(bin_gt, bin_pre):.4f} | 3D Density: {compute_3d_density(segmented_sparse):.4f}")
    print(
        f"Post-interp Dice: {compute_dice(bin_gt, bin_post):.4f} | "
        f"Jaccard: {compute_jaccard(bin_gt, bin_post):.4f} | "
        f"2D Density: {compute_2d_density(bin_post):.4f} | "
        f"3D Density: {compute_3d_density(dense_recon > 127):.4f}"
    )

    # Save side-by-side synthetic comparison image (GT | Pre-Interp | Post-Interp)
    assets_dir = Path(__file__).resolve().parent / "assets"
    assets_dir.mkdir(exist_ok=True)
    panel = np.hstack([bin_gt, bin_pre, bin_post])
    panel_bgr = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
    w = bin_gt.shape[1]
    for idx, label in enumerate(["Ground Truth", "Sparse Pre-Interp", "5th-Order Spline"]):
        cv2.putText(
            panel_bgr,
            label,
            (idx * w + 6, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(assets_dir / "synthetic_comparison.png"), panel_bgr)


if __name__ == "__main__":
    main()
