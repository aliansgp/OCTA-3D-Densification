"""OCTA 3D Densification & Reconstruction Pipeline.

Clean reference implementation of:
Janani, P., Abdollahian, S. A., Amanollahi, M., Seyedin, S., Arabalibeik, H.,
Dehghani, S., Riazi-Esfahani, H., & Khalili Pour, E. (2026).
"A software approach for the densification of sparse OCTA volumes to achieve
3D visualization of retinal vasculature." Discover Medicine, 3, 113.
DOI: 10.1007/s44337-026-00676-8
"""

from .interpolation import densify_volume_spline, project_en_face_std
from .metrics import compute_2d_density, compute_3d_density, compute_dice, compute_jaccard
from .registration import binarize_en_face, register_ecc
from .segmentation import align_bscan_stack, segment_retinal_layer, segment_vessels_hsv

__all__ = [
    "align_bscan_stack",
    "binarize_en_face",
    "compute_2d_density",
    "compute_3d_density",
    "compute_dice",
    "compute_jaccard",
    "densify_volume_spline",
    "project_en_face_std",
    "register_ecc",
    "segment_retinal_layer",
    "segment_vessels_hsv",
]
