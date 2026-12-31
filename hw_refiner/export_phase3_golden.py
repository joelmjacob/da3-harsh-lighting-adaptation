"""Phase 3 Exporter: Lock W8A12_Q4.8 bit-true golden spec, .mem ROM/weight files, & RTL test vectors.

Exports a self-contained `hw_golden/` bundle ready for SystemVerilog / cocotb / Verilator:
  - config.json              : frozen Q-formats, shifts, LUT specs, CSR register map, BRAM budget
  - weights_mem/*.mem        : 8-bit two's-complement weights & 32-bit aligned biases ($readmemh)
  - luts_mem/*.mem           : ln_m_lut (129), sqrt_lut (256), exp_p2_lut (257) ($readmemh)
  - vectors/*.npz            : full-frame integer inputs & expected outputs + hazard flags
  - vectors/smoke_64x64_*.mem: fast-sim RTL smoke test vectors (4,096 pixels)
  - phase3_verification_report.json
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hw_refiner.fixed_point import BitTrueConfRefiner, FixedPointConfig

CKPT_PATH = os.path.join(ROOT, "checkpoints", "trackA2_hw_conf_only_folded.pt")
GV_SRC_DIR = os.path.join(ROOT, "results", "20261230_064001_trackA2_hw_eval", "golden_vectors")
OUT_DIR = os.path.join(ROOT, "hw_golden")
W_MEM_DIR = os.path.join(OUT_DIR, "weights_mem")
LUT_MEM_DIR = os.path.join(OUT_DIR, "luts_mem")
VEC_DIR = os.path.join(OUT_DIR, "vectors")


def _write_hex_mem(path: str, arr: np.ndarray, bits: int) -> None:
    mask = (1 << bits) - 1
    hex_w = (bits + 3) // 4
    with open(path, "w", encoding="utf-8") as f:
        for val in arr.reshape(-1):
            f.write(f"{int(val) & mask:0{hex_w}x}\n")


def _read_signed_hex_mem(path: str, bits: int) -> np.ndarray:
    vals = []
    sign_bit = 1 << (bits - 1)
    mod = 1 << bits
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            v = int(s, 16)
            if v >= sign_bit:
                v -= mod
            vals.append(v)
    return np.array(vals, dtype=np.int64)


def main():
    for d in (OUT_DIR, W_MEM_DIR, LUT_MEM_DIR, VEC_DIR):
        os.makedirs(d, exist_ok=True)

    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = FixedPointConfig(
        name="W8A12_Q4.8",
        act_bits=12,
        act_fb=8,
        w_bits=8,
        w_fb_default=5,
        per_layer_w_fb=True,
        hist_bins=64,
    )
    mfx = BitTrueConfRefiner(ck["folded_state_dict"], cfg)

    # 1. Export all 12 layers' quantized weights (8-bit) & biases (32-bit aligned to act_fb+w_fb)
    layer_meta = []
    total_w = 0
    total_b = 0
    for ln in mfx.w_q:
        wq = mfx.w_q[ln]
        bq = mfx.b_q[ln]
        assert np.all(wq >= -128) and np.all(wq <= 127), f"Weight overflow in {ln}"
        assert np.all(bq >= -(1 << 31)) and np.all(bq < (1 << 31)), f"Bias int32 overflow in {ln}"
        safe = ln.replace(".", "_")
        w_file = os.path.join(W_MEM_DIR, f"{safe}_w.mem")
        b_file = os.path.join(W_MEM_DIR, f"{safe}_b.mem")
        _write_hex_mem(w_file, wq, 8)
        _write_hex_mem(b_file, bq, 32)
        out_fb = mfx.c_logit_fb if ln == "conf_head" else cfg.act_fb
        rshift = (cfg.act_fb + mfx.w_fb[ln]) - out_fb
        layer_meta.append({
            "name": ln,
            "w_shape": list(wq.shape),
            "b_shape": list(bq.shape),
            "w_fb": int(mfx.w_fb[ln]),
            "act_fb": int(cfg.act_fb),
            "out_fb": int(out_fb),
            "rshift": int(rshift),
            "w_mem": f"weights_mem/{safe}_w.mem",
            "b_mem": f"weights_mem/{safe}_b.mem",
        })
        total_w += int(wq.size)
        total_b += int(bq.size)

    # Round-trip check: reload every .mem file from disk and compare exact ints
    for meta in layer_meta:
        w_rt = _read_signed_hex_mem(os.path.join(OUT_DIR, meta["w_mem"]), 8).reshape(meta["w_shape"])
        b_rt = _read_signed_hex_mem(os.path.join(OUT_DIR, meta["b_mem"]), 32).reshape(meta["b_shape"])
        assert np.array_equal(w_rt, mfx.w_q[meta["name"]]), f"Weight .mem round-trip failed for {meta['name']}"
        assert np.array_equal(b_rt, mfx.b_q[meta["name"]]), f"Bias .mem round-trip failed for {meta['name']}"
    print(f"[PASS] Exported & round-trip verified 12 layers ({total_w} weights int8, {total_b} biases int32, total={total_w+total_b} params)")

    # 2. Export LUT ROMs (.mem)
    _write_hex_mem(os.path.join(LUT_MEM_DIR, "ln_m_lut.mem"), mfx.luts["ln_m_lut"], 16)
    _write_hex_mem(os.path.join(LUT_MEM_DIR, "sqrt_lut.mem"), mfx.luts["sqrt_lut"], 16)
    _write_hex_mem(os.path.join(LUT_MEM_DIR, "exp_p2_lut.mem"), mfx.luts["exp_p2_lut"], 16)
    print(f"[PASS] Exported ROM LUTs: ln_m_lut (129x16b), sqrt_lut (256x16b), exp_p2_lut (257x16b) | ln2_q={int(mfx.luts['ln2_q'])}")

    # 3. Run full-frame golden verification across all 5 NPZs & save integer golden vectors
    scene_reports = {}
    global_acc_peaks: dict[str, int] = {}
    for p in sorted(glob.glob(os.path.join(GV_SRC_DIR, "*.npz"))):
        nm = os.path.basename(p)
        d = np.load(p)
        res = mfx.forward_int(d["raw_depth"], d["raw_conf"], d["rgb_01"])
        rgb_u8 = np.clip(np.round(d["rgb_01"] * 255.0), 0, 255).astype(np.uint8)
        d_in_q = np.clip(np.round(np.maximum(d["raw_depth"], 1e-3) * 512.0), 1, 65535).astype(np.uint16)
        c_in_q = np.clip(np.round(np.maximum(d["raw_conf"], 0.0) * 1024.0), 0, 65535).astype(np.uint16)

        # Verify exact wire pass-through on depth!
        assert np.array_equal(res["d_ref_q"].astype(np.uint16), d_in_q), "Depth pass-through mismatch!"

        c_fp = d["conf_ref"]
        lg_fp = d["c_logit"].squeeze(1)
        c_err = np.abs(res["conf_ref_f"] - c_fp)
        c_rel = c_err / np.maximum(c_fp, 1e-3)
        lg_err = np.abs(res["c_logit_f"].squeeze(1) - lg_fp)

        rel_slice = c_rel[1:] if nm == "corner_cases.npz" else c_rel
        rhos = []
        if nm != "corner_cases.npz":
            for s in range(c_fp.shape[0]):
                rv = float(spearmanr(c_fp[s].ravel()[::2], res["conf_ref_f"][s].ravel()[::2]).statistic)
                if np.isfinite(rv):
                    rhos.append(rv)

        for k, v in res["acc_peaks"].items():
            global_acc_peaks[k] = max(global_acc_peaks.get(k, 0), int(v))

        # Flag occupancy summary
        fl = res["flags"]
        scene_reports[nm] = {
            "shape": list(d["raw_depth"].shape),
            "c_abs_max": round(float(c_err.max()), 5),
            "c_abs_mean": round(float(c_err.mean()), 5),
            "c_rel_max_pct": round(float(rel_slice.max() * 100.0), 3),
            "c_rel_p99_pct": round(float(np.quantile(rel_slice, 0.99) * 100.0), 3),
            "c_logit_max_err": round(float(lg_err.max()), 5),
            "c_logit_mean_err": round(float(lg_err.mean()), 5),
            "spearman_min": round(min(rhos), 6) if rhos else None,
            "flag_pct": {
                "glare": round(float(((fl & 1) != 0).mean() * 100.0), 2),
                "shadow": round(float(((fl & 2) != 0).mean() * 100.0), 2),
                "edge": round(float(((fl & 4) != 0).mean() * 100.0), 2),
                "clamp": round(float(((fl & 8) != 0).mean() * 100.0), 2),
            },
            "acc_peak_max": int(max(res["acc_peaks"].values())),
        }

        np.savez_compressed(
            os.path.join(VEC_DIR, nm.replace(".npz", "_fx.npz")),
            rgb_u8=rgb_u8,
            d_in_uq7_9=d_in_q,
            c_in_uq6_10=c_in_q,
            d_out_uq7_9=res["d_ref_q"].astype(np.uint16),
            c_out_uq6_10=res["conf_ref_q"].astype(np.uint16),
            c_logit_q10=res["c_logit_q"].astype(np.int16),
            ref_q8=res["ref_q"].astype(np.int16),
            flags_u4=res["flags"].astype(np.uint8),
            fp32_conf_ref=c_fp.astype(np.float32),
            fp32_c_logit=lg_fp.astype(np.float32),
        )
        print(f"  {nm:26s} | c_rel p99={scene_reports[nm]['c_rel_p99_pct']:4.2f}% max={scene_reports[nm]['c_rel_max_pct']:4.2f}% | "
              f"lg_max={scene_reports[nm]['c_logit_max_err']:.4f} | rho={scene_reports[nm]['spearman_min']}")

    # 4. Export compact 64x64 fast-sim smoke test vectors (from soh_realistic_harsh view 0 harsh patch [100:164, 120:184])
    sh = np.load(os.path.join(GV_SRC_DIR, "soh_realistic_harsh.npz"))
    crop_d = sh["raw_depth"][0:1, 100:164, 120:184]
    crop_c = sh["raw_conf"][0:1, 100:164, 120:184]
    crop_r = sh["rgb_01"][0:1, :, 100:164, 120:184]
    smoke = mfx.forward_int(crop_d, crop_c, crop_r)
    s_rgb_u8 = np.clip(np.round(crop_r[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)  # (64,64,3)
    s_d_q = np.clip(np.round(np.maximum(crop_d[0], 1e-3) * 512.0), 1, 65535).astype(np.uint16)
    s_c_q = np.clip(np.round(np.maximum(crop_c[0], 0.0) * 1024.0), 0, 65535).astype(np.uint16)

    # Mode 1 (Analytic Option 4) integer reference on same 64x64 patch (+ float parity check)
    from hw_refiner.analytic_baseline import AnalyticCueCalibrator
    def _analytic_int(rgb_u8_chw: np.ndarray, d_q_hw: np.ndarray, c_q_hw: np.ndarray,
                      b_sh_q8: int = 141, b_gl_q8: int = 115, min_mult_q8: int = 64) -> np.ndarray:
        r, g, b = rgb_u8_chw[0].astype(np.int64), rgb_u8_chw[1].astype(np.int64), rgb_u8_chw[2].astype(np.int64)
        y_u8 = np.clip((218 * r + 732 * g + 74 * b + 512) >> 10, 0, 255)
        max_c = np.maximum(np.maximum(r, g), b)
        u_gl = np.clip(((max_c - 209) * 1713) >> 8, 0, 256)
        gl_q8 = (u_gl * u_gl) >> 8
        v_sh = np.clip(((46 - y_u8) * 1606) >> 8, 0, 256)
        sh_q8 = (v_sh * v_sh) >> 8
        f_sh = 256 - ((b_sh_q8 * sh_q8 + 128) >> 8)
        f_gl = 256 - ((b_gl_q8 * gl_q8 + 128) >> 8)
        mult_q8 = np.clip((f_sh * f_gl + 128) >> 8, min_mult_q8, 256)
        c_clamped = np.maximum(c_q_hw.astype(np.int64), 1)
        return np.clip((c_clamped * mult_q8 + 128) >> 8, 0, 65535).astype(np.uint16)

    s_mode1_c_q = _analytic_int(s_rgb_u8.transpose(2, 0, 1), s_d_q, s_c_q)
    ab_fp = AnalyticCueCalibrator(b_sh=0.55, b_gl=0.45, b_gr=0.0, min_mult=0.25)
    _, ab_c_fp, _, _ = ab_fp(torch.from_numpy(crop_d), torch.from_numpy(crop_c), torch.from_numpy(crop_r))
    mode1_abs_err = np.abs(s_mode1_c_q.astype(np.float32) / 1024.0 - ab_c_fp[0].numpy())
    mode1_rel_err = mode1_abs_err / np.maximum(ab_c_fp[0].numpy(), 1e-3)

    # Pack 1 pixel input stimulus per line (56-bit hex in 64-bit word): {8'b0, R[7:0], G[7:0], B[7:0], d_q[15:0], c_q[15:0]}
    with open(os.path.join(VEC_DIR, "smoke_64x64_in.mem"), "w", encoding="utf-8") as fi, \
         open(os.path.join(VEC_DIR, "smoke_64x64_exp.mem"), "w", encoding="utf-8") as fe, \
         open(os.path.join(VEC_DIR, "smoke_64x64_mode0_exp.mem"), "w", encoding="utf-8") as f0, \
         open(os.path.join(VEC_DIR, "smoke_64x64_mode1_exp.mem"), "w", encoding="utf-8") as f1:
        for y in range(64):
            for x in range(64):
                r8, g8, b8 = int(s_rgb_u8[y, x, 0]), int(s_rgb_u8[y, x, 1]), int(s_rgb_u8[y, x, 2])
                dq, cq = int(s_d_q[y, x]), int(s_c_q[y, x])
                in_word = (r8 << 48) | (g8 << 40) | (b8 << 32) | (dq << 16) | cq
                fi.write(f"{in_word:014x}\n")
                # Expected output (36-bit hex): {flags[3:0], d_out[15:0], c_out[15:0]}
                fl4 = int(smoke["flags"][0, y, x]) & 0xF
                dout = int(smoke["d_ref_q"][0, y, x]) & 0xFFFF
                cout = int(smoke["conf_ref_q"][0, y, x]) & 0xFFFF
                fe.write(f"{(fl4 << 32) | (dout << 16) | cout:09x}\n")
                f0.write(f"{(fl4 << 32) | (dq << 16) | cq:09x}\n")
                f1.write(f"{(fl4 << 32) | (dq << 16) | int(s_mode1_c_q[y, x]):09x}\n")
    print(f"[PASS] Exported fast-sim smoke vectors (Mode 0/1/2, 4,096 px) | ref_q8={int(smoke['ref_q'][0,0,0,0])} | "
          f"Mode1 vs FP32 abs_max={mode1_abs_err.max():.5f} rel_p99={np.quantile(mode1_rel_err, 0.99)*100:.2f}%")

    # 5. Exact BRAM sizing for W_MAX = 504 (square 504x504 lunar + 280x504 video + 266x504 stereo)
    W_MAX = 504
    W2 = W_MAX // 2  # 252
    # Causal streaming line-buffer counts (exact RTL row delays):
    #   stem 3x3 (6 ch @ W_MAX): 2 rows
    #   down 2x2 s=2 (8 ch @ W_MAX): 1 row
    #   ctx_blocks 4x dilated 3x3 DW d=(1,2,4,6) (16 ch @ W2): 2*(1+2+4+6)=26 rows
    #   bilinear 2x up (16 ch @ W2): 1 row
    #   x6 skip FIFO (6 ch @ W_MAX): 1(stem)+1(down)+26(ctx)+2(up)=30 rows (exact causal alignment)
    #   sideband FIFO {flags[3:0], d_q[15:0], c_q[15:0]} (36b @ W_MAX): 30 rows
    ctx_rows_lo = 2 * (1 + 2 + 4 + 6)  # 26 rows @ W2
    skip_rows_hi = 30                  # exact causal row latency @ W_MAX (28 in model_hw ideal + 2 stem/up align)
    lb_elems = W_MAX * 2 * 6 + W_MAX * 8 + W2 * ctx_rows_lo * 16 + W2 * 16 + W_MAX * skip_rows_hi * 6
    lb_kb_12b = lb_elems * 1.5 / 1024.0
    lb_kb_16b = lb_elems * 2.0 / 1024.0
    sideband_kb = (W_MAX * skip_rows_hi * 36) / (8.0 * 1024.0)
    w_kb = (total_w * 1 + total_b * 4) / 1024.0
    lut_kb = (129 + 256 + 257) * 2 / 1024.0
    max_pk = max(global_acc_peaks.values())
    acc_min_bits = int(math.ceil(math.log2(max_pk + 1))) + 1

    spec = {
        "ip_name": "glare_shadow_conf_calib_hw",
        "checkpoint": "checkpoints/trackA2_hw_conf_only_folded.pt",
        "checkpoint_sha256": "90CD33763539443A712F0E6B0D085BBF36DCB0EB453F3D2EEBDE6FD091C736A1",
        "quant_config": {
            "name": cfg.name,
            "weights": "INT8 signed, per-layer power-of-2 w_fb",
            "biases": "INT32 signed, aligned to (act_fb + w_fb)",
            "activations": "INT12 signed Q4.8 (ReLU6 hidden in [0, 1536] == [0.0, 6.0]; pre-add pw_out INT12 [-2048, +2047] is provably lossless before h_lo+pw_out ReLU6 clamp)",
            "accumulator": f"INT24 signed recommended (measured peak={max_pk:,}, min_signed_bits={acc_min_bits})",
            "rgb_in": "3x UINT8 (R, G, B)",
            "depth_in_out": "UQ7.9 (16-bit unsigned, [0, 127.998], min clamp 1 LSB, exact pass-through)",
            "conf_in_out": "UQ6.10 (16-bit unsigned, [0, 63.999])",
            "c_logit": "INT13 signed Q3.10 clamped [-2560, +1024] == [-2.5, +1.0]",
            "exp_lut": "257x UINT16 UQ4.12 over [-2.5, +1.5], step=1/64 (exact shift >>4; values 336..18357 fit in 15b; indices 0..224 used after clamp)",
            "ln_m_lut": "129x UINT16 Q0.8 over ln(1+k/128), ln2_q=177 (values 0..177 fit in 8b; exported uniform 16b)",
            "sqrt_lut": "256x UINT16 Q4.4-scaled (sqrt(k/256)*256, values 0..255 fit in 8b; exported uniform 16b)",
            "hist_median": "64 bins on [-3.0, 5.0), bin_w=0.125=2^-3 (exact shift >>5), 256B LUTRAM; 1-frame lag in streaming Mode 2, or 2-pass/ext ref_log_d for single still frames",
            "analytic_mode1": "b_sh_q8=141 (0.55), b_gl_q8=115 (0.45), min_mult_q8=64 (0.25), round-half-up >>8",
            "hazard_flags": "4-bit sideband: [0]=glare(max_c>209), [1]=shadow(Y<46), [2]=edge(gr_q8>64), [3]=clamp(d<=1e-3 or c<=0)",
        },
        "geometry_limits": {"H_MAX": 504, "W_MAX": 504, "odd_hw_supported": True, "ddr_barriers": 0},
        "memory_budget_wmax_504": {
            "weights_plus_bias_KB": round(w_kb, 2),
            "luts_KB_uniform16b": round(lut_kb, 2),
            "hist_lutram_B": 256,
            "skip_rows_hi_exact": skip_rows_hi,
            "compute_line_buffers_12b_packed_KB": round(lb_kb_12b, 2),
            "compute_line_buffers_16b_aligned_KB": round(lb_kb_16b, 2),
            "sideband_fifo_30rows_36b_KB": round(sideband_kb, 2),
            "total_onchip_12b_KB": round(lb_kb_12b + sideband_kb + w_kb + lut_kb, 2),
            "total_onchip_16b_KB": round(lb_kb_16b + sideband_kb + w_kb + lut_kb, 2),
            "bram36k_compute_only_12b": round((lb_kb_12b + w_kb + lut_kb) / 4.5, 1),
            "bram36k_compute_only_16b": round((lb_kb_16b + w_kb + lut_kb) / 4.5, 1),
            "bram36k_total_with_sideband_12b": round((lb_kb_12b + sideband_kb + w_kb + lut_kb) / 4.5, 1),
            "bram36k_total_with_sideband_16b": round((lb_kb_16b + sideband_kb + w_kb + lut_kb) / 4.5, 1),
            "macs_per_frame_280x504_M": 161.44,
            "macs_per_frame_504x504_M": round(161.44 * (504 / 280), 2),
            "mac_units_30fps_200MHz_280x504": 24.2,
            "mac_units_30fps_200MHz_504x504": round(24.2 * (504 / 280), 1),
        },
        "axi_lite_csr_map": {
            "0x00": "CTRL: [0]=start/en, [2:1]=mode (0=Bypass+Flags, 1=Analytic, 2=CNN), [3]=use_ext_ref_log_d, [4]=soft_reset",
            "0x04": "STATUS: [0]=busy, [1]=frame_done, [2]=overflow_sticky, [3]=ref_valid",
            "0x08": "FRAME_DIM: [15:0]=width (<=504), [31:16]=height (<=504)",
            "0x0C": "CUE_THRESH: [7:0]=glare_u8(209), [15:8]=shadow_u8(46), [23:16]=edge_u8(64)",
            "0x10": "ANALYTIC_GAIN: [8:0]=b_sh_q8(141), [17:9]=b_gl_q8(115), [26:18]=min_mult_q8(64)",
            "0x14": "REF_LOG_D_EXT: [15:0]=signed Q4.8 external ref_log_d override (still-image mode)",
            "0x18": "REF_LOG_D_OBS: [15:0]=last frame computed hist64 ref_log_d (read-only)",
            "0x1C": "W_LOAD_ADDR: weight/bias BRAM write address (auto-increment on 0x20 write)",
            "0x20": "W_LOAD_DATA: runtime-loadable weight/bias word (swappable checkpoints w/o resynth)",
        },
        "layers": layer_meta,
    }
    with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    with open(os.path.join(OUT_DIR, "phase3_verification_report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "config": cfg.name,
            "acc_peaks": global_acc_peaks,
            "acc_min_signed_bits": acc_min_bits,
            "smoke_64x64": {
                "source": "soh_realistic_harsh.npz[view=0, y=100:164, x=120:184]",
                "ref_q8": int(smoke["ref_q"][0, 0, 0, 0]),
                "mode1_vs_fp32_abs_max": round(float(mode1_abs_err.max()), 5),
                "mode1_vs_fp32_rel_p99_pct": round(float(np.quantile(mode1_rel_err, 0.99) * 100.0), 3),
                "mode1_vs_fp32_rel_max_pct": round(float(mode1_rel_err.max() * 100.0), 3),
            },
            "scenes": scene_reports,
        }, f, indent=2)

    print(f"\n[DONE] Phase 3 golden bundle written to: {OUT_DIR}")
    print(f"  Global peak accumulator: {max_pk:,} -> min {acc_min_bits}b signed (recommend INT24)")
    print(f"  W_MAX=504 BRAM36k (logical, compute only): {spec['memory_budget_wmax_504']['bram36k_compute_only_12b']} (12b) | {spec['memory_budget_wmax_504']['bram36k_compute_only_16b']} (16b)")
    print(f"  W_MAX=504 BRAM36k (logical, incl 30-row sideband FIFO): {spec['memory_budget_wmax_504']['bram36k_total_with_sideband_12b']} (12b) | {spec['memory_budget_wmax_504']['bram36k_total_with_sideband_16b']} (16b)")


if __name__ == "__main__":
    main()
