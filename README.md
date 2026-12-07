# 3D Retinal Vasculature Densification from Sparse OCTA B-Scans

Reference Python implementation of the software-based 3D OCTA densification and reconstruction pipeline published in ***Discover Medicine* (2026)**:

> **A software approach for the densification of sparse OCTA volumes to achieve 3D visualization of retinal vasculature**  
> Pooya Janani, **Seyed Ali Abdollahian**, Mobina Amanollahi, Sanaz Seyedin, Hossein Arabalibeik, Shakiba Dehghani, Hamid Riazi-Esfahani, and Elias Khalili Pour  
> *Discover Medicine*, 3, 113 (2026) · [DOI: 10.1007/s44337-026-00676-8](https://doi.org/10.1007/s44337-026-00676-8)

---

## Pipeline Overview

Commercial 70 kHz SD-OCTA systems (e.g., Optovue RTVue-XR) acquire sparse 304-B-scan volumes (~10 µm inter-slice spacing) that exhibit step artifacts in 3D rendering. This lightweight, hardware-independent pipeline reconstructs isotropic 3D retinal vasculature in four stages:

1. **Pre-processing & Lateral Alignment (`align_bscan_stack`)**: Pairwise 2D cross-correlation to reduce residual inter-slice x-axis jitter.
2. **HSV Layer & Vessel Segmentation (`segment_retinal_layer`, `segment_vessels_hsv`)**: Isolates superficial/deep/full retinal layers via boundary-line hue thresholding (`0–10°` / `170–180°` red, `40–70°` green) with column-wise gap filling, followed by blood-flow vessel segmentation (`0–10°` / `160–180°`, `3×3` median filter, morphological closing/opening).
3. **5th-Order Spline Densification & *En Face* Projection (`densify_volume_spline`, `project_en_face_std`)**: Resamples `(304, H, W)` volumes to `(601, H, W)` isotropic grids along the y-axis via 5th-order B-spline interpolation and computes depth-wise standard deviation *en face* projections.
4. **ECC Registration & Quantitative Evaluation (`register_ecc`, `compute_dice`, `compute_3d_density`)**: Aligns reconstructed *en face* maps to reference projections using Enhanced Correlation Coefficient (ECC) affine optimization (up to 5,000 iterations, `1e-6` convergence) and computes Dice, Jaccard, 2D density, and 3D volumetric vessel density.

![4-Phase OCTA 3D Densification Pipeline](assets/pipeline_overview.png)

---

## Reported Benchmark Results (Table 1, 16 Clinical Eyes)

| Retinal Layer | Pre-Interp Dice | Post-Interp Dice | Pre-Interp 3D Density | Post-Interp 3D Density |
| :--- | :---: | :---: | :---: | :---: |
| **Full Retina** | `0.4028 ± 0.0161` | **`0.8321 ± 0.0148`** | `0.0778 ± 0.0125` | **`0.2095 ± 0.0331`** |
| **Superficial (SCP)** | `0.3599 ± 0.0184` | **`0.7993 ± 0.0309`** | `0.0907 ± 0.0124` | **`0.2118 ± 0.0270`** |
| **Deep (DCP)** | `0.2591 ± 0.0327` | **`0.6871 ± 0.0624`** | `0.0618 ± 0.0170` | **`0.1974 ± 0.0465`** |

---

## Quick Start (Synthetic Demo)

```bash
pip install -r requirements.txt
python demo_synthetic.py
python -m unittest discover -s tests -v
```

`demo_synthetic.py` generates a **purely synthetic** 3D retinal vessel phantom, subsamples it into sparse BGR B-scans, runs the full 4-stage pipeline, and reports pre- vs. post-interpolation Dice, Jaccard, and 2D/3D vessel density.

To reproduce Section 4 / Fig. 6 on public volumetric OCTA data, download the **OCTA-500** dataset (Li et al., *Med. Image Anal.* 2024;93:103092) and pass extracted B-scan stacks into `densify_volume_spline` and `project_en_face_std`.

![OCTA-500 Public Dataset 2D and 3D Validation (Fig. 6)](assets/octa500_validation.png)

---

## Ethics Approval, Clinical Context & Data Policy

- **Research Disclaimer & License:** Released under the **MIT License** for academic and research use only; this software is not a certified medical device.

- **Clinical Origin & Translation:** The research concept and clinical motivation originated with **Dr. Elias Khalili Pour** (Retina Ward, Farabi Eye Hospital, Tehran University of Medical Sciences). Building on this research, **Pooya Janani** is developing the follow-on clinical software product aimed at helping ophthalmologists and clinicians improve diagnostic assessment in clinical practice.
- **Ethics Approval:** The clinical study associated with this method was conducted in accordance with the Declaration of Helsinki and approved by the **Tehran University of Medical Sciences Ethics Committee (Approval No. `IR.TUMS.FARABIH.REC.1403.024`)** at Farabi Eye Hospital. All participants provided informed consent.
- **Data Availability:** **No clinical or patient-identifiable OCTA images are included in this repository.** Per the published Data Availability statement, the clinical dataset (16 eyes: 9 healthy controls, 7 diabetic retinopathy) is available only upon reasonable request from the corresponding authors.

---

## Citation

```bibtex
@article{janani2026octa3d,
  title   = {A software approach for the densification of sparse OCTA volumes to achieve 3D visualization of retinal vasculature},
  author  = {Janani, Pooya and Abdollahian, Seyed Ali and Amanollahi, Mobina and Seyedin, Sanaz and Arabalibeik, Hossein and Dehghani, Shakiba and Riazi-Esfahani, Hamid and Khalili Pour, Elias},
  journal = {Discover Medicine},
  volume  = {3},
  pages   = {113},
  year    = {2026},
  doi     = {10.1007/s44337-026-00676-8}
}
```
