"""Generate reproducible extra RTL regression .mem vectors from hw_golden/.

Creates:
  - hw_golden/vectors/odd_19x21_{in,exp}.mem     (odd HxW replicate/crop check)
  - hw_golden/vectors/eth3d_v0_{in,mode0_exp,mode1_exp,exp}.mem (266x504 full frame)
  - hw_golden/vectors/lunar_pit_{in,mode0_exp,mode1_exp,exp}.mem (504x504 full frame)
  - hw_golden/vectors/corner_v1_{in,mode0_exp,mode1_exp,exp}.mem (280x504 extreme clamp/glare/shadow)
Prints exact ref_q8 values for ModelSim generic overrides.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hw_refiner.fixed_point import BitTrueConfRefiner, FixedPointConfig

CKPT_PATH = os.path.join(ROOT, "checkpoints", "trackA2_hw_conf_only_folded.pt")
GV_SRC_DIR = os.path.join(ROOT, "results", "20261230_064001_trackA2_hw_eval", "golden_vectors")
VEC_DIR = os.path.join(ROOT, "hw_golden", "vectors")


def analytic_int(rgb_u8_chw: np.ndarray, c_q_hw: np.ndarray,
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


def dump_case(mfx: BitTrueConfRefiner, prefix: str, d_f: np.ndarray, c_f: np.ndarray, r_f: np.ndarray, full_modes: bool = True) -> int:
    res = mfx.forward_int(d_f[None], c_f[None], r_f[None])
    H, W = d_f.shape
    rgb_u8 = np.clip(np.round(r_f * 255.0), 0, 255).astype(np.uint8)  # (3,H,W)
    d_q = np.clip(np.round(np.maximum(d_f, 1e-3) * 512.0), 1, 65535).astype(np.uint16)
    c_q = np.clip(np.round(np.maximum(c_f, 0.0) * 1024.0), 0, 65535).astype(np.uint16)
    c_m1 = analytic_int(rgb_u8, c_q) if full_modes else None

    in_path = os.path.join(VEC_DIR, f"{prefix}_in.mem")
    exp2_path = os.path.join(VEC_DIR, f"{prefix}_exp.mem")
    with open(in_path, "w", encoding="utf-8") as fi, open(exp2_path, "w", encoding="utf-8") as f2:
        f0 = open(os.path.join(VEC_DIR, f"{prefix}_mode0_exp.mem"), "w", encoding="utf-8") if full_modes else None
        f1 = open(os.path.join(VEC_DIR, f"{prefix}_mode1_exp.mem"), "w", encoding="utf-8") if full_modes else None
        try:
            for y in range(H):
                for x in range(W):
                    r8, g8, b8 = int(rgb_u8[0, y, x]), int(rgb_u8[1, y, x]), int(rgb_u8[2, y, x])
                    dq, cq = int(d_q[y, x]), int(c_q[y, x])
                    fi.write(f"{(r8 << 48) | (g8 << 40) | (b8 << 32) | (dq << 16) | cq:014x}\n")
                    fl4 = int(res["flags"][0, y, x]) & 0xF
                    dout = int(res["d_ref_q"][0, y, x]) & 0xFFFF
                    cout = int(res["conf_ref_q"][0, y, x]) & 0xFFFF
                    f2.write(f"{(fl4 << 32) | (dout << 16) | cout:09x}\n")
                    if f0 is not None:
                        f0.write(f"{(fl4 << 32) | (dq << 16) | cq:09x}\n")
                        f1.write(f"{(fl4 << 32) | (dq << 16) | int(c_m1[y, x]):09x}\n")
        finally:
            if f0 is not None:
                f0.close()
                f1.close()
    ref_q8 = int(res["ref_q"][0, 0, 0, 0])
    print(f"Exported {prefix:14s} | H={H:3d} W={W:3d} ({H*W:6d} px) | ref_q8={ref_q8}")
    return ref_q8


def main():
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = FixedPointConfig(name="W8A12_Q4.8", act_bits=12, act_fb=8, w_bits=8, w_fb_default=5, per_layer_w_fb=True, hist_bins=64)
    mfx = BitTrueConfRefiner(ck["folded_state_dict"], cfg)

    sh = np.load(os.path.join(GV_SRC_DIR, "soh_realistic_harsh.npz"))
    dump_case(mfx, "odd_19x21", sh["raw_depth"][0, 100:119, 120:141], sh["raw_conf"][0, 100:119, 120:141], sh["rgb_01"][0, :, 100:119, 120:141], full_modes=False)

    eth = np.load(os.path.join(GV_SRC_DIR, "eth3d_electro_real.npz"))
    dump_case(mfx, "eth3d_v0", eth["raw_depth"][0], eth["raw_conf"][0], eth["rgb_01"][0], full_modes=True)

    lun = np.load(os.path.join(GV_SRC_DIR, "lunar_real_pit.npz"))
    dump_case(mfx, "lunar_pit", lun["raw_depth"][0], lun["raw_conf"][0], lun["rgb_01"][0], full_modes=True)

    cor = np.load(os.path.join(GV_SRC_DIR, "corner_cases.npz"))
    # View 0 contains extreme clamp/zeros, View 1 glare/shadow stress
    dump_case(mfx, "corner_v0", cor["raw_depth"][0], cor["raw_conf"][0], cor["rgb_01"][0], full_modes=True)


if __name__ == "__main__":
    main()
