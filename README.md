# Harsh-Lighting Adaptation & Calibration for Depth Anything 3 (DA3-BASE)

Edge-efficient adaptation of **Depth Anything 3 (`DA3-BASE`)** for robotics, drone, and orbital perception under severe specular glare and cast shadows—keeping the `86.6M` DinoV2 backbone and camera encoder/decoder frozen while training a clean-anchored `DualDPT` head (`15.39M`) and a `48.5K`-parameter physics-cued `GlareShadowRefiner`.

Trained and benchmarked end-to-end on a single **free Tesla T4 GPU (`< 3.1 GB` peak VRAM, `~153 ms/frame` multi-view inference)**, with a standalone CLI exporting interactive 3D `.glb` point clouds.

---

## Key Engineering Findings

1. **Shadows—not glare—drive depth collapse in `DA3-BASE`:** Diagnostic ablations showed hard cast shadows account for ~93% of global scale drift, accompanied by severe confidence overestimation inside dark pixels (`conf(sh/mid) = 1.14` on real lunar pits and `1.33` on real perspective scenes).
2. **Clean-frame anchoring prevents drift without collapsing dynamic range:** Pinning 25% of every gradient-accumulated step (`GRAD_ACCUM=8`) to frozen clean teacher outputs cut clean-image drift by 70–85% across all four domains while beating frozen `DA3-BASE` on both **Legacy Hard Ovals (`-5.6%`)** and **Realistic Lighting (`-4.8%`)**.
3. **Harsher localised corruptions generalise better than mild ones:** `step5a_anchored` (trained on harsh localised shadow/glare dropouts) beat `step5b_realistic` even on the unseen Realistic Lighting benchmark (`0.0397` vs `0.0414`).
4. **Honest external LiDAR verification (ETH3D, 27 scenes):** Against survey-grade laser-scanner ground truth, `step5a_anchored` improved all 4 metrics across every regime on strictly unseen scenes and lowered physical uncertainty error (`LiDAR ConfAl`) across all 6 test splits. A Phase-2 single-domain LiDAR fine-tune (`step9_lidar_sup`) further improved `LiDAR ConfAl` (`0.7905 -> 0.7547`) but caused `6.4x` out-of-domain forgetting on outdoor colour scenes (`SOH`), confirming why multi-domain clean anchoring is essential.

---

## Architecture & Compute Budget

| Component | Status | Parameters | Role |
| :--- | :--- | :---: | :--- |
| `DinoV2` Backbone | Frozen | `86.58M` | Preserves pretrained 3D visual priors |
| `CameraEnc` + `CameraDec` | Frozen | `33.40M` | Preserves multi-view pose & ray geometry |
| `DualDPT` Depth Head | Fine-tuned (`LR=4e-6`) | `15.39M` | Recovers spatial depth context under shadows/glare |
| `GlareShadowRefiner` | Trained (`LR=5e-4`) | `48.5K` | Multi-scale dilated residual depth + confidence calibration from illumination cues |

* **Training Footprint (`step5a_anchored`):** `2.46 GB` peak VRAM, `300.5s` (`80` steps x `8` micro-steps) on a single T4 GPU.
* **Inference Speed:** `~153 ms/frame` on warmed-up T4 (`1.22s` for 8 views at `280x504`); `~13 ms` overhead on stereo pairs (`0.198s -> 0.211s`) via a reversible PyTorch forward hook inside native `DepthAnything3.inference()`.

---

## Quantitative Results

### 1. Multi-Domain 2x3 Cross-Benchmark (`sel_score` = `0.7 * MedAl + 0.3 * U`, 4 Domains Equal, Lower Better)

| Model | Realistic Lighting (`sel_score`) | vs Frozen | Legacy Hard Oval (`sel_score`) | vs Frozen |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen `DA3-BASE`** | `0.0417` | — | `0.0568` | — |
| **`step5a_anchored` (Release)** | **`0.0397`** | **`-4.8%`** | **`0.0536`** | **`-5.6%`** |
| `step5b_realistic` | `0.0414` | `-0.7%` | `0.0566` | `-0.4%` |

![Multi-domain summary](assets/step5a_anchored_summary.png)

### 2. Real Unpaired Harsh-Lighting Verification (Zero Synthetic Overlays)

Evaluated on **30 real NASA LROC NAC lunar collapse pits/craters** (`F1nnSBK/lunar-pits-dataset` test split) and real high-contrast perspective scenes (`eth3d_electro`, `SOH`):

| Group | Model | `std_ratio` (Target ~1.0) | `mid_Δ` | `harsh_Δ` | `conf(sh/mid)` ↓ | `conf(gl/mid)` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Real Lunar Pits (`n=30`)** | Frozen `DA3-BASE` | `1.0000` | `0.0000` | `0.0000` | `1.1432` | `1.0415` |
| **Real Lunar Pits (`n=30`)** | `step5a_anchored` | **`0.9983`** | `0.0011` | `0.0017` | `1.1341` | `1.0443` |
| **Real Lunar Pits (`n=30`)** | `step5b_realistic` | `0.9920` | `0.0014` | `0.0016` | **`1.0930`** | **`1.0370`** |
| **Real Perspective (`n=2`)** | Frozen `DA3-BASE` | `1.0000` | `0.0000` | `0.0000` | `1.3321` | `0.9089` |
| **Real Perspective (`n=2`)** | `step5a_anchored` | **`0.9956`** | `0.0050` | `0.0093` | `1.3329` | **`0.9028`** |

![Real unpaired lunar and perspective visuals](assets/step6_real_eval_visuals.png)

### 3. ETH3D Laser-Scanner Metric Ground Truth (Strictly Unseen Scenes, `n=6`) & Forgetting Ablation

| Regime | Model | `AbsRel` ↓ | `δ1 (<1.25)` ↑ | `RMSE (m)` ↓ | `LiDAR ConfAl` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`clean`** | Frozen `DA3-BASE` | `0.0646` | `92.10%` | `1.1576` | `0.7905` |
| **`clean`** | **`step5a_anchored`** | **`0.0638`** | **`92.22%`** | **`1.1472`** | `0.7741` |
| **`clean`** | `step9_lidar_sup` | `0.0657` | `92.12%` | `1.1552` | **`0.7547`** |
| **`realistic_both`** | Frozen `DA3-BASE` | `0.0704` | `91.32%` | `1.2914` | `0.8722` |
| **`realistic_both`** | **`step5a_anchored`** | **`0.0700`** | `91.33%` | `1.2887` | `0.8610` |
| **`realistic_both`** | `step9_lidar_sup` | `0.0703` | **`91.38%`** | **`1.2882`** | **`0.8526`** |
| **`hard_oval_both`** | Frozen `DA3-BASE` | `0.0726` | `88.82%` | `1.3195` | `0.8003` |
| **`hard_oval_both`** | **`step5a_anchored`** | **`0.0722`** | `88.93%` | **`1.3160`** | `0.7843` |
| **`hard_oval_both`** | `step9_lidar_sup` | `0.0732` | **`89.05%`** | `1.3201` | **`0.7758`** |

**Cross-Domain Outdoor Forgetting Check (`SOH`, `MedAl` vs Frozen Clean):**
* `step5a_anchored`: `clean = 0.0107`, `harsh = 0.1273` (vs Frozen `0.1450`), `std_ratio = 0.9977`
* `step9_lidar_sup` (21 grayscale ETH3D scenes only): `clean = 0.0688`, `harsh = 0.1551`, `std_ratio = 0.9610`

![ETH3D LiDAR ground-truth comparison](assets/step8_eth3d_lidar_gt_visuals.png)

---

## Quickstart: Standalone Inference & 3D `.glb` Export

1. Clone [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) and install dependencies (`pip install -r requirements.txt`).
2. Download the release checkpoint (`track1_step5a_anchored_best.pt` (https://github.com/joelmjacob/da3-harsh-lighting-adaptation/releases/download/v1.0/track1_step5a_anchored_best.pt)) and run:

```bash
# Single image, folder of frames, or MP4 video -> exports scene.glb + mini_npz + preview.png
python scripts/infer_da3_adapted.py \
  --input /path/to/images_or_video.mp4 \
  --checkpoint /path/to/track1_step5a_anchored_best.pt \
  --repo_dir /path/to/Depth-Anything-3 \
  --mode compare \
  --max_frames 8
```

![Frozen vs Adapted 3D GLB comparison](assets/step7_glb_comparison_preview.png)

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── scripts/
│   └── infer_da3_adapted.py      # Self-contained inference & 3D .glb export CLI
├── assets/                       # Curated benchmark, real-lunar, and LiDAR error figures
└── reports/                      # Raw JSON evaluation logs (Steps 5a, 5b, 6, 8, 9)
```

## Datasets & Attribution
* Base model: `depth-anything/DA3-BASE` (Apache 2.0)
* Training/evaluation data: ETH3D Two-View Stereo (CC BY-NC-SA 4.0), NASA LROC NAC Crater Tiles (Zenodo `6386231`) and Lunar Pits (`F1nnSBK/lunar-pits-dataset`, MIT), and Depth-Anything-3 bundled example assets (`robot_unitree.mp4`, `SOH`).
