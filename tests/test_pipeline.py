"""Unit tests for the OCTA 3D densification pipeline (synthetic data only)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demo_synthetic import make_synthetic_octa_phantom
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


class TestOcta3DPipeline(unittest.TestCase):
    def test_end_to_end_synthetic_pipeline(self) -> None:
        gt_vol, sparse_bgr = make_synthetic_octa_phantom(
            n_dense_y=64, height_z=48, width_x=64, stride=2
        )
        aligned_bgr, _ = align_bscan_stack(sparse_bgr)
        self.assertEqual(aligned_bgr.shape, sparse_bgr.shape)

        segmented = np.stack(
            [
                segment_vessels_hsv(
                    aligned_bgr[i], layer_mask=segment_retinal_layer(aligned_bgr[i])
                )
                for i in range(aligned_bgr.shape[0])
            ],
            axis=0,
        )
        self.assertEqual(segmented.shape, (32, 48, 64))
        self.assertGreater(int((segmented > 0).sum()), 0)

        dense = densify_volume_spline(segmented, target_slices=64, order=5)
        self.assertEqual(dense.shape, (64, 48, 64))

        en_face_gt = project_en_face_std(gt_vol)
        en_face_rec = project_en_face_std(dense)
        aligned_rec, warp = register_ecc(en_face_gt, en_face_rec)
        self.assertEqual(aligned_rec.shape, en_face_gt.shape)
        self.assertEqual(warp.shape, (2, 3))

        bin_gt = binarize_en_face(en_face_gt)
        bin_rec = binarize_en_face(aligned_rec)
        dice = compute_dice(bin_gt, bin_rec)
        jaccard = compute_jaccard(bin_gt, bin_rec)

        self.assertGreater(dice, 0.5)
        self.assertGreater(jaccard, 0.3)
        self.assertGreater(compute_2d_density(bin_rec), 0.0)
        self.assertGreater(compute_3d_density(dense > 127), 0.0)


if __name__ == "__main__":
    unittest.main()
