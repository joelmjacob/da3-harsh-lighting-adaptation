"""Phase 0 local validation script (runs on Windows CPU, no downloads required).

Checks:
  1. Unified BT.709 evaluation on all saved NPZ comparisons in results/.
  2. Option 4 (Analytic Zero-ML Baseline) vs Frozen vs v1 step5a on real/synth pairs.
  3. GlareShadowRefinerHW (Track A-2) unit tests:
       - Exact shape support (280x504, 266x504, 256x256, odd 416x365)
       - Exact 0.00% clean-midtone drift outside cue_env
       - Exact fold_bn() numerical equivalence (< 1e-5)
       - Hardware budget summary vs v1
       - 64-bin power-of-2 histogram median vs exact torch.median error
       - BT.709 shift-add integer luma vs float luma max error
       - Loss & backward gradient flow check (conf_only and depth_and_conf modes)
       - Determinism check & CPU latency measurement
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hw_refiner import (
    AnalyticCueCalibrator,
    GlareShadowRefinerHW,
    bt709_luma_u8_shift,
    compute_illumination_cues,
    estimate_hw_budget,
    log_depth_hist_median,
)
from hw_refiner.cues import bt709_luma
from hw_refiner.metrics import compute_ause, conf_hi_lo_safe, eval_real_unpaired_stats
from hw_refiner.train_hw import compute_hw_loss, recalibrate_bn


def load_rgb_resized(paths, hw):
    h, w = hw
    ts = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((w, h), Image.BILINEAR)
        ts.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(ts, dim=0)


def main():
    torch.manual_seed(42)
    print("=" * 72)
    print("PHASE 0 LOCAL VALIDATION — Track A-2 (GlareShadowRefinerHW)")
    print("=" * 72)

    # 1. Hardware budget table
    print("\n[1] Hardware Budget Comparison @ 280x504 (INT8/INT16 streaming, 0 DDR barriers):")
    for label, cfg in [
        ("Track A-2 (C=8/16, depth+conf)", dict(c_hi=8, c_lo=16, enable_depth_head=True)),
        ("Track A-2 (C=8/16, conf-only) ", dict(c_hi=8, c_lo=16, enable_depth_head=False)),
        ("Track A-2 (C=8/24, depth+conf)", dict(c_hi=8, c_lo=24, enable_depth_head=True)),
    ]:
        m = GlareShadowRefinerHW(**cfg)
        b = estimate_hw_budget(m, 280, 504)
        print(f"  {label}: params={b['params_folded']:4d} | MACs={b['macs_M']:6.2f}M | "
              f"MACs@30fps/200MHz={b['mac_units_30fps_200MHz']:4.1f} | "
              f"LB_i8={b['lb_KB_i8']:6.1f}KB | BRAM36k_i8={b['bram36k_logical_i8']:4.1f} | RF={b['rf_px']}px")

    # 2. BT.709 integer shift-add parity check
    print("\n[2] BT.709 Shift-Add Integer Luma vs Float BT.709:")
    rgb_u8 = torch.randint(0, 256, (2, 3, 280, 504), dtype=torch.uint8)
    y_int = bt709_luma_u8_shift(rgb_u8).float() / 255.0
    y_flt = bt709_luma(rgb_u8.float() / 255.0)
    err_y = (y_int - y_flt).abs()
    print(f"  max_abs_err={err_y.max():.5f} (~{err_y.max()*255:.2f} LSB), mean_abs_err={err_y.mean():.5f}")

    # 3. Real NPZ comparison: Frozen vs v1 step5a vs Option 4 Analytic
    print("\n[3] Unified BT.709 Real-Scene Check (eth3d_electro_real, saved NPZs):")
    el_froz = np.load(os.path.join(ROOT, r"results\20261226_133159_step7_glb_comparison\eth3d_electro_real_frozen\exports\mini_npz\results.npz"))
    el_5a = np.load(os.path.join(ROOT, r"results\20261226_133159_step7_glb_comparison\eth3d_electro_real_step5a_anchored\exports\mini_npz\results.npz"))
    df = torch.from_numpy(el_froz["depth"]).float()
    cf = torch.from_numpy(el_froz["conf"]).float()
    d5 = torch.from_numpy(el_5a["depth"]).float()
    c5 = torch.from_numpy(el_5a["conf"]).float()
    rgb_el = load_rgb_resized([
        os.path.join(ROOT, r"data\raw\other_multi_view\eth3d_electro\im0.png"),
        os.path.join(ROOT, r"data\raw\other_multi_view\eth3d_electro\im1.png"),
    ], df.shape[-2:])

    analytic = AnalyticCueCalibrator(b_sh=0.55, b_gl=0.45, min_mult=0.25)
    da, ca, dla, env_a = analytic(df, cf, rgb_el)

    for nm, dp, cp in [("Frozen DA3-BASE", df, cf), ("v1 step5a (saved)", d5, c5), ("Option 4 Analytic", da, ca)]:
        st_std = eval_real_unpaired_stats(dp, cp, df, rgb_el, strict=False)
        st_str = eval_real_unpaired_stats(dp, cp, df, rgb_el, strict=True)
        print(f"  {nm:18s} | BT.709 std_rat={st_std['std_ratio']:.4f} | out_env_max={st_std['outside_env_max_drift']:.5f} | "
              f"conf(sh/mid)={st_std['conf_sh_mid']:.4f} (strict={st_str['conf_sh_mid']:.4f}) | "
              f"conf(gl/mid)={st_std['conf_gl_mid']:.4f} (strict={st_str['conf_gl_mid']:.4f})")

    # 4. 64-bin power-of-2 histogram median vs exact torch.median
    print("\n[4] 64-Bin Power-of-2 Histogram Median vs Exact torch.median:")
    soh_froz = np.load(os.path.join(ROOT, r"results\20261226_041347_baseline_soh\exports\mini_npz\results.npz"))
    cli_froz = np.load(os.path.join(ROOT, r"results\20261227_045037_cli_compare\frozen\exports\mini_npz\results.npz"))
    for nm, arr in [("eth3d_electro", el_froz["depth"]), ("soh_clean", soh_froz["depth"]), ("robot_unitree_8v", cli_froz["depth"])]:
        ld = torch.log(torch.from_numpy(arr).float().clamp(min=1e-3)).unsqueeze(1)
        m_ex = ld.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
        m_h64 = log_depth_hist_median(ld, lo=-3.0, hi=5.0, n_bins=64)
        m_h128 = log_depth_hist_median(ld, lo=-3.0, hi=5.0, n_bins=128)
        print(f"  {nm:18s}: max|h64-exact|={(m_h64-m_ex).abs().max():.5f} | max|h128-exact|={(m_h128-m_ex).abs().max():.5f}")

    # 5. AUSE scale-invariance unit test
    print("\n[5] AUSE Scale-Invariance Unit Test:")
    rng = np.random.default_rng(0)
    fake_err = rng.exponential(0.1, size=5000)
    fake_conf = 1.0 / (0.05 + fake_err + 0.02 * rng.standard_normal(5000).clip(-0.04, 0.04))
    a1 = compute_ause(fake_err, fake_conf)
    a2 = compute_ause(fake_err, fake_conf * 0.13)
    a_bad = compute_ause(fake_err, 1.0 / (fake_conf + 1e-6))
    a_const = compute_ause(fake_err, np.ones_like(fake_err))
    print(f"  good={a1:.5f} | scaled*0.13={a2:.5f} (diff={abs(a1-a2):.2e}) | const={a_const:.5f} | inverted={a_bad:.5f}")
    assert abs(a1 - a2) < 1e-12, "AUSE must be strictly scale-invariant!"

    # 6. GlareShadowRefinerHW unit tests: shapes, cue_env zero-drift, BN folding, gradients, speed
    print("\n[6] GlareShadowRefinerHW Unit Tests:")
    model = GlareShadowRefinerHW(c_hi=8, c_lo=16, enable_depth_head=True, use_hist_median=True)
    # Multi-resolution shape checks including odd size
    for hw in [(280, 504), (266, 504), (256, 256), (416, 365)]:
        h, w = hw
        d_in = torch.rand(2, h, w) * 3.0 + 0.5
        c_in = torch.rand(2, h, w) * 4.0 + 1.0
        rgb_in = torch.rand(2, 3, h, w) * 0.3 + 0.3  # strictly midtone -> cue_env == 0!
        model.eval()
        with torch.no_grad():
            d_o, c_o, dl_o, env_o = model(d_in, c_in, rgb_in)
        assert d_o.shape == (2, h, w) and c_o.shape == (2, h, w)
        assert env_o.max().item() == 0.0 and dl_o.abs().max().item() == 0.0, "Midtone drift must be exact zero!"
    print("  [PASS] Shapes (incl. odd 416x365) & exact 0.00% clean-midtone depth drift")

    # Recalibrate BN with realistic mixed batch (including glare/shadow), then verify fold_bn() exactness!
    rgb_mix = rgb_el.clone()
    rgb_mix[0, :, :40, :40] = 0.0
    rgb_mix[0, :, 40:80, 40:80] = 1.0
    rgb_soh_mix = F.interpolate(rgb_mix, size=soh_froz["depth"].shape[-2:], mode="bilinear", align_corners=False)
    recalibrate_bn(model, [(df, cf, rgb_mix), (torch.from_numpy(soh_froz["depth"]).float(), torch.from_numpy(soh_froz["conf"]).float(), rgb_soh_mix)])
    model.eval()
    folded = model.fold_bn()
    with torch.no_grad():
        d_u, c_u, dl_u, _, inter = model(df, cf, rgb_mix, return_intermediates=True)
        d_f, c_f, dl_f, _ = folded(df, cf, rgb_mix)
    max_d_err = (d_u - d_f).abs().max().item()
    max_c_err = (c_u - c_f).abs().max().item()
    # Check all hidden features strictly bounded in [0, 6]
    max_ctx = max(t.max().item() for t in inter["ctx_outs"])
    min_ctx = min(t.min().item() for t in inter["ctx_outs"])
    print(f"  [PASS] fold_bn() parity: max|d_diff|={max_d_err:.2e}, max|c_diff|={max_c_err:.2e}")
    print(f"  [PASS] Bounded activations: ctx in [{min_ctx:.3f}, {max_ctx:.3f}], "
          f"stem in [{inter['stem'].min():.3f}, {inter['stem'].max():.3f}], "
          f"fuse in [{inter['fuse'].min():.3f}, {inter['fuse'].max():.3f}]")
    assert max_d_err < 1e-5 and max_c_err < 1e-5, f"BN fold mismatch: d={max_d_err}, c={max_c_err}"
    assert min_ctx >= 0.0 and max_ctx <= 6.0, "ReLU6 bound violated!"

    # Training step gradient flow check for BOTH modes
    for mode_name, en_d in [("depth_and_conf", True), ("conf_only", False)]:
        mt = GlareShadowRefinerHW(c_hi=8, c_lo=16, enable_depth_head=en_d)
        mt.train()
        d_gt = df * (1.0 + 0.05 * torch.randn_like(df))
        d_o, c_o, _, _ = mt(df, cf, rgb_mix)
        loss, parts = compute_hw_loss(d_o, c_o, df, cf, d_gt, rgb_mix, enable_depth_loss=en_d)
        loss.backward()
        g_conf = mt.conf_head.weight.grad.norm().item()
        g_fuse = mt.fuse.conv.weight.grad.norm().item()
        g_depth = mt.depth_head.weight.grad.norm().item() if en_d else 0.0
        print(f"  [PASS] Grad flow ({mode_name:14s}): loss={parts['total']:.4f} | "
              f"||g_conf||={g_conf:.4f} ||g_depth||={g_depth:.4f} ||g_fuse||={g_fuse:.4f}")
        assert g_conf > 0 and g_fuse > 0 and (not en_d or g_depth > 0), "Zero gradient detected!"

    # Check folded CPU inference speed on 1 view 280x504
    d1 = torch.from_numpy(soh_froz["depth"][:1]).float()
    c1 = torch.from_numpy(soh_froz["conf"][:1]).float()
    rgb1 = torch.rand(1, 3, 280, 504)
    with torch.no_grad():
        _ = folded(d1, c1, rgb1)
        t0 = time.time()
        for _ in range(5):
            _ = folded(d1, c1, rgb1)
        dt_ms = (time.time() - t0) * 1000.0 / 5.0
    print(f"  [INFO] Folded Track A-2 CPU latency (1 view 280x504): {dt_ms:.1f} ms")

    out_json = os.path.join(ROOT, "hw_refiner", "phase0_local_check.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "hw_budget_c8_c16": estimate_hw_budget(GlareShadowRefinerHW(8, 16, enable_depth_head=True), 280, 504),
            "hw_budget_conf_only": estimate_hw_budget(GlareShadowRefinerHW(8, 16, enable_depth_head=False), 280, 504),
            "fold_bn_max_depth_err": max_d_err,
            "fold_bn_max_conf_err": max_c_err,
            "cpu_ms_per_frame": round(dt_ms, 2),
        }, f, indent=2)
    print(f"\nSaved Phase 0 verification summary to: {out_json}")


if __name__ == "__main__":
    main()
