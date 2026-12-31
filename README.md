# Harsh-Lighting Adaptation & Streaming FPGA IP Core for Depth Anything 3 (`DA3-BASE`)

Edge-efficient adaptation and **simulation-verified FPGA RTL IP core** for **Depth Anything 3 (`DA3-BASE`)** under severe specular glare and cast shadows — spanning:

1. **Software Adaptation Study (`v1.0`):** Clean-anchored `DualDPT` fine-tuning + physics-cued `GlareShadowRefiner` (`48.5K` params) on a single T4 GPU (`< 3.1 GB` VRAM, `~153 ms/frame`), with standalone `.glb` export CLI.
2. **Hardware-Native Co-Design & FPGA IP Core (`v2.0` / `v1.0.0-sim`):** Bit-true pure-integer `W8A12_Q4.8` **3-mode streaming SystemVerilog IP core** (`glare_shadow_conf_calib_top`, `0` DDR frame barriers, exact depth pass-through, runtime-loadable `2,889` params via AXI4-Lite CSRs), verified **`0-LSB EXACT`** across **`1,654,724` pixel checks** in ModelSim Intel FPGA Starter Edition 2020.1 (`0` lint warnings, `0` protocol errors).

---

## Algorithm Flowchart & Hardware Architecture

![Algorithm Flowchart](docs/diagrams/algorithm_flowchart.png)

![Hardware Architecture Block Diagram](docs/diagrams/hardware_architecture.png)

*(Vector `.svg` versions are included in [`docs/diagrams/`](docs/diagrams/).)*

---

## Track A-2 Hardware Co-Design & Verified FPGA IP Core (`v1.0.0-sim`)

### Why a New Hardware-Native Architecture?
Auditing the `v1` software `GlareShadowRefiner` (`48.5K` params) revealed it required `6.76 GMAC/frame`, `6× GroupNorm + exact median()` (`7` DDR frame barriers), and `27.1M GELU/frame` — while `91.6%` of `v1`'s `sel_score` gain came from `DualDPT` fine-tuning rather than the refiner. **Track A-2** replaces it with a streaming-native, BN-folded, `ReLU6`-bounded, `2,889`-parameter IP core (`0` DDR barriers in video mode, exact `d_out == d_in` depth pass-through after Phase 2 pruned the near-identity depth head).

### Verified IP Core Performance (`@ 200 MHz`, ModelSim 2020.1)

| Mode / Benchmark | Resolution | Latency | Frame Time / Throughput | Verification |
| :--- | :---: | :---: | :---: | :---: |
| **Mode 0:** Bypass + 4b Flags | `504×266..504` | `508 cyc` (`2.54 µs`) | `II = 1.00` (`200 Mpx/s`) | **`0-LSB EXACT`** |
| **Mode 1:** Analytic Opt 4 (0-ML) | `504×266..504` | `508 cyc` (`2.54 µs`) | `II = 1.00` (`200 Mpx/s`) | **`0-LSB EXACT`** |
| **Mode 2:** Track A-2 CNN (`eth3d_v0`) | `504×266` | `218,782 cyc` (`1.094 ms`) | `8.81 ms` (`113.5 fps`) | **`0-LSB EXACT`** |
| **Mode 2:** Track A-2 CNN (`corner_v0`) | `504×280` | `218,782 cyc` (`1.094 ms`) | `9.23 ms` (`108.3 fps`) | **`0-LSB EXACT`** |
| **Mode 2:** Track A-2 CNN (`lunar_pit`) | `504×504` | `218,782 cyc` (`1.094 ms`) | `15.98 ms` (`62.6 fps`) | **`0-LSB EXACT`** |

* **On-Chip Budget (`H_MAX = W_MAX = 504`, `161` `INT8×INT12` mults):**
  * **Default (`EXTRA_BANKS=1, INCLUDE_DEPTH_FIFO=1, SKIP_ROWS_CAP=42`):** `559.47 KB` (`124.3` logical BRAM36k)
  * **Compact (`EXTRA_BANKS=0, INCLUDE_DEPTH_FIFO=0, SKIP_ROWS_CAP=40`):** `472.85 KB` (`105.1` logical BRAM36k, `-15.5%`)
* **Strict Lint & Verification:** `vlog -sv -lint` **`0` errors / `0` warnings** across 16 RTL + 3 TB modules; **8/8** unit tests; **16/16** top-level checks in both Default & Compact configs (CSR `wstrb`/`RO`/`W1C`/`CUE_THRESH`/`ANALYTIC_GAIN`, bursty backpressure, odd `21×19`, multi-frame auto `hist64`, mid-frame `soft_reset`, `overflow_sticky` fault injection, full `2,889`-param CSR reload); **`0` protocol errors** on `sim/axi_protocol_checker.sv`.
* **Fixed-Point vs. FP32 Accuracy (`W8A12_Q4.8`):** `c_rel p99 = 1.66%–1.93%`, `min Spearman ρ = 0.9954–0.9996`, `0` NaN/Inf, peak accumulator `479,206` (`INT24` signed).

### Track A-2 Scientific Evaluation & Honest Limitations (Unified BT.709, Colab T4)

| Model | Unseen ETH3D Clean `ConfAl` / `AUSE` ↓ | Unseen Real `ConfAl` / `AUSE` ↓ | Unseen Hard Oval `ConfAl` / `AUSE` ↓ | Lunar `sh/mid` ↓ | `persp` `out_env_Δ` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen `DA3-BASE` | `0.7905 / 0.4960` | `0.8705 / 0.4336` | `0.8002 / 0.3184` | `1.1333` | `0.00000` |
| Option 4 (Mode 1) | `0.8263 / 0.5218` | `0.8865 / 0.4750` | `0.8294 / 0.4292` | **`0.7667`** | `0.00000` |
| `v1_step5a` (ref) | `0.7741 / 0.4678` | `0.8575 / 0.4221` | `0.7843 / 0.3082` | `1.1239` | `0.06250` |
| **`Track A-2 conf_only` (Mode 2)** | **`0.7798 / 0.4715`** | **`0.8415`** / `0.4511` | **`0.7556`** / `0.3400` | `1.1373` | **`0.00000`** |

![Track A-2 evaluation summary](assets/trackA2_summary.png)

* **Honest limitation:** `Track A-2 conf_only` improves `ConfAl` across all 6 ETH3D splits and multi-domain `AUSE` (`0.3358 / 0.3010` vs. Frozen `0.3377 / 0.3067`), but **regresses `AUSE` on corrupted unseen ETH3D** vs. Frozen and `v1_step5a`. A Phase 1.5 ground-truth diagnostic (`phase1b_conf_calib_hw.ipynb`, rejected as golden model) showed raw RGB illumination cues correlate weakly with LiDAR depth error (`|ρ| ≤ 0.099`), while `log_raw_conf` (`-0.307`) and `log_d_rel_mean` (`+0.181`) dominate. Because weights hot-load via CSRs `0x1C/0x20`, future stronger checkpoints drop in with zero re-synthesis.

### Quick Reproduce (ModelSim Intel FPGA Starter Edition 2020.1)

```powershell
# Default suite (~95s): strict lint + 8 unit tests + Default & Compact top-level configs
powershell -ExecutionPolicy Bypass -File sim\run_modelsim.ps1

# Optional: regenerate full-frame vectors (504x266, 504x504, 504x280) & run full-frame regression
python sim\export_extra_vectors.py
powershell -ExecutionPolicy Bypass -File sim\run_modelsim.ps1 -FullFrame
```

Full datasheet, CSR map, C99/Python drivers, and SDC integration checklist: **[`docs/IP_INTEGRATION_GUIDE.md`](docs/IP_INTEGRATION_GUIDE.md)**.

---

## `v1.0` Software Adaptation Results (`step5a_anchored` vs. Frozen `DA3-BASE`)

*(Preserved from the original software study — trained on a single T4 GPU, `2.46 GB` peak VRAM, `300.5s`.)*

| Model | Realistic Lighting (`sel_score` ↓) | vs Frozen | Legacy Hard Oval (`sel_score` ↓) | vs Frozen |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen `DA3-BASE`** | `0.0417` | — | `0.0568` | — |
| **`step5a_anchored` (`v1.0`)** | **`0.0397`** | **`-4.8%`** | **`0.0536`** | **`-5.6%`** |
| `step5b_realistic` | `0.0414` | `-0.7%` | `0.0566` | `-0.4%` |

![Multi-domain summary](assets/step5a_anchored_summary.png)
![Real unpaired lunar and perspective visuals](assets/step6_real_eval_visuals.png)
![ETH3D LiDAR ground-truth comparison](assets/step8_eth3d_lidar_gt_visuals.png)
![Frozen vs Adapted 3D GLB comparison](assets/step7_glb_comparison_preview.png)

### Standalone `v1.0` Inference & 3D `.glb` Export
Download [`track1_step5a_anchored_best.pt`](https://github.com/joelmjacob/da3-harsh-lighting-adaptation/releases/download/v1.0/track1_step5a_anchored_best.pt) and run:

```bash
python scripts/infer_da3_adapted.py \
  --input /path/to/images_or_video.mp4 \
  --checkpoint /path/to/track1_step5a_anchored_best.pt \
  --repo_dir /path/to/Depth-Anything-3 \
  --mode compare \
  --max_frames 8
```

---

## Repository Structure

```text
├── README.md
├── .gitignore
├── requirements.txt
├── rtl/                  # 16 vendor-agnostic IEEE 1800-2012 SV modules + filelist.f + README.md
├── sim/                  # ModelSim 2020.1 runner, Makefile, AXI protocol checker, unit & top TBs
├── drivers/              # Bare-metal C99 CSR header + Python/PYNQ/cosim driver
├── constraints/          # Generic 200 MHz SDC timing-constraint template
├── docs/                 # IP_INTEGRATION_GUIDE.md + SVG/PNG algorithm & hardware diagrams
├── hw_refiner/           # Track A-2 PyTorch model, cues, losses, and bit-true W8A12_Q4.8 golden model
├── hw_golden/            # Frozen .mem weights, LUT ROMs, config.json, smoke & odd vectors
├── checkpoints/          # Compact folded Track A-2 checkpoint (61.7 KB)
├── notebooks/            # Colab T4 training & Phase 1.5 ablation notebooks
├── scripts/              # v1.0 standalone inference & .glb export CLI
├── assets/               # Benchmark & Track A-2 evaluation figures
└── reports/              # Raw JSON evaluation reports (Steps 5a, 5b, 6, 8, 9, Track A-2)
```

## Datasets & Attribution
* Base model: `depth-anything/DA3-BASE` (Apache 2.0)
* Training/evaluation data: ETH3D Two-View Stereo (CC BY-NC-SA 4.0), NASA LROC NAC Crater Tiles (Zenodo `6386231`) and Lunar Pits (`F1nnSBK/lunar-pits-dataset`, MIT), and Depth-Anything-3 bundled example assets (`robot_unitree.mp4`, `SOH`).
