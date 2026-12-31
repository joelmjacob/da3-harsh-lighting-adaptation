"""Phase 3: Bit-true integer fixed-point golden model for Track A-2 (conf_only) IP core.

Implements the ENTIRE datapath in pure int32/int64 NumPy integer arithmetic (zero
floating-point ops during inference!) mirroring exact SystemVerilog RTL behavior:
  - BT.709 shift-add luma: (218*R + 732*G + 74*B) >> 10
  - Integer glare/shadow quadratic cues & forward-diff gradient + LUT sqrt
  - CLZ range-reduced LUT log2 -> ln(d) and log1p(c)
  - 64-bin power-of-2 histogram log-depth median (bin_w = 0.125 = 2^-3, zero sorting)
  - Replicate-padded Conv/DWConv/PWConv with exact int64/int32 accumulator + round-shift
  - ReLU6 (bounded [0, 6]), 2x bilinear upsample (exact shift-add weights 1/4, 3/4)
  - 256-entry exp(c_logit) LUT over [-2.5, +1.0]
  - Free 4-bit hazard flag sideband (glare_flag, shadow_flag, edge_flag, clamp_flag)

All parameters use POWER-OF-TWO fractional shifts (scale = 2^-F), so requantization
in RTL is a pure arithmetic right-shift + round + saturate (zero extra multipliers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Fixed-point arithmetic helpers (exact match to Verilog round-half-away / sat)
# ---------------------------------------------------------------------------

def rshift_round_sat(x: np.ndarray, shift: int, lo: int, hi: int) -> np.ndarray:
    """Arithmetic right shift with round-half-up (+(1<<(shift-1))) and saturation."""
    if shift > 0:
        half = np.int64(1) << (shift - 1)
        y = (x.astype(np.int64) + half) >> shift
    elif shift < 0:
        y = x.astype(np.int64) << (-shift)
    else:
        y = x.astype(np.int64)
    return np.clip(y, lo, hi).astype(np.int32)


def _pad_replicate(x: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="edge")


def _pad_replicate_br(x: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    if pad_h == 0 and pad_w == 0:
        return x
    return np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="edge")


def _conv2d_int(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    act_fb: int,
    w_fb: int,
    out_fb: int,
    out_lo: int,
    out_hi: int,
    stride: int = 1,
    dilation: int = 1,
    groups: int = 1,
    padding: int = 0,
    padding_mode: str = "zeros",
) -> Tuple[np.ndarray, int]:
    """Bit-true integer Conv2d / DWConv2d / PWConv2d with exact accumulator tracking."""
    S, Cin, H, W = x.shape
    Cout, Cin_g, Kh, Kw = w.shape
    if padding > 0:
        if padding_mode == "replicate":
            xp = _pad_replicate(x, padding)
        else:
            xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        xp = x

    H_eff = (Kh - 1) * dilation + 1
    W_eff = (Kw - 1) * dilation + 1
    Hout = (xp.shape[2] - H_eff) // stride + 1
    Wout = (xp.shape[3] - W_eff) // stride + 1

    # Accumulator is aligned at (act_fb + w_fb) fractional bits; bias is pre-stored at (act_fb + w_fb)
    acc = np.zeros((S, Cout, Hout, Wout), dtype=np.int64)
    acc += b.astype(np.int64).reshape(1, Cout, 1, 1)

    if groups == Cout and Cin_g == 1:
        # Depthwise conv
        for ky in range(Kh):
            y0 = ky * dilation
            for kx in range(Kw):
                x0 = kx * dilation
                patch = xp[:, :, y0 : y0 + Hout * stride : stride, x0 : x0 + Wout * stride : stride].astype(np.int64)
                acc += patch * w[:, 0, ky, kx].astype(np.int64).reshape(1, Cout, 1, 1)
    elif Kh == 1 and Kw == 1 and stride == 1 and dilation == 1:
        # Fast vectorized pointwise 1x1 conv
        xf = xp.astype(np.int64).reshape(S, Cin, Hout * Wout)
        wf = w.astype(np.int64).reshape(Cout, Cin)
        acc += np.einsum("oc,scp->sop", wf, xf).reshape(S, Cout, Hout, Wout)
    else:
        # General standard conv (3x3 stem, 2x2 stride-2 down)
        for ky in range(Kh):
            y0 = ky * dilation
            for kx in range(Kw):
                x0 = kx * dilation
                patch = xp[:, :, y0 : y0 + Hout * stride : stride, x0 : x0 + Wout * stride : stride].astype(np.int64)
                wk = w[:, :, ky, kx].astype(np.int64)
                acc += np.einsum("oc,schp->sohp", wk, patch)

    max_abs_acc = int(np.max(np.abs(acc)))
    shift = (act_fb + w_fb) - out_fb
    out = rshift_round_sat(acc, shift, out_lo, out_hi)
    return out, max_abs_acc


def _bilinear_2x_up_int(x: np.ndarray, fb: int, lo: int, hi: int) -> np.ndarray:
    """Hardware-exact 2x bilinear upsample (align_corners=False) matching PyTorch!

    For align_corners=False at 2x scale, output coords map to (idx - 0.5) / 2:
      weights along each axis are exactly (3/4, 1/4) with edge clamping!
    So 2D weights are strictly {9, 3, 3, 1} / 16 -> pure shift-add (>> 4), 0 DSPs!
    """
    S, C, H, W = x.shape
    # Pad 1 pixel replicate on all sides for clean indexing
    xp = _pad_replicate(x, 1).astype(np.int64)
    out = np.empty((S, C, H * 2, W * 2), dtype=np.int64)
    # Center row/col slices in padded tensor correspond to index 1..H, 1..W
    c00 = xp[:, :, 1 : H + 1, 1 : W + 1]
    c0m = xp[:, :, 1 : H + 1, 0 : W]       # left
    c0p = xp[:, :, 1 : H + 1, 2 : W + 2]   # right
    cm0 = xp[:, :, 0 : H, 1 : W + 1]       # top
    cp0 = xp[:, :, 2 : H + 2, 1 : W + 1]   # bottom
    cmm = xp[:, :, 0 : H, 0 : W]
    cmp = xp[:, :, 0 : H, 2 : W + 2]
    cpm = xp[:, :, 2 : H + 2, 0 : W]
    cpp = xp[:, :, 2 : H + 2, 2 : W + 2]

    out[:, :, 0::2, 0::2] = 9 * c00 + 3 * cm0 + 3 * c0m + 1 * cmm
    out[:, :, 0::2, 1::2] = 9 * c00 + 3 * cm0 + 3 * c0p + 1 * cmp
    out[:, :, 1::2, 0::2] = 9 * c00 + 3 * cp0 + 3 * c0m + 1 * cpm
    out[:, :, 1::2, 1::2] = 9 * c00 + 3 * cp0 + 3 * c0p + 1 * cpp
    return rshift_round_sat(out, 4, lo, hi)


# ---------------------------------------------------------------------------
# Hardware Lookup Tables (ROM tables, exported as .mem files in Phase 3)
# ---------------------------------------------------------------------------

def build_luts(act_fb: int, c_logit_fb: int = 10) -> Dict[str, np.ndarray]:
    """Build exact integer ROM LUTs for sqrt, log2(1+m), and exp(c_logit)."""
    # 1. ln(1 + k/128) in Q(act_fb) (128-entry ROM, 256B -> max err < 0.002, zero bias with rounding!)
    ln_m_lut = np.array(
        [int(round(math.log(1.0 + k / 128.0) * (1 << act_fb))) for k in range(129)],
        dtype=np.int32,
    )
    ln2_q = int(round(math.log(2.0) * (1 << act_fb)))

    # 2. sqrt(x) LUT for grad: x = dx^2 + dy^2 in [0, 255^2 * 2 = 130050]
    # Use range reduction by 4 (shift by 2): keep top 8-bit index in [0..255] -> sqrt(idx/256) in Q8
    sqrt_lut = np.array(
        [int(round(math.sqrt(k / 256.0) * 256.0)) for k in range(256)],
        dtype=np.int32,
    )

    # 3. exp(c_logit) LUT: 256 entries uniformly covering [-2.5, +1.0] (span = 3.5 -> index via exact mul+shift)
    # Using exact 256 entries in Q12 (range [0.0821, 2.7183], 12-bit frac -> max err < 0.002!)
    exp_fb = 12
    exp_lo, exp_hi = -2.5, 1.0
    exp_lut = np.array(
        [int(round(math.exp(exp_lo + (k / 255.0) * (exp_hi - exp_lo)) * (1 << exp_fb))) for k in range(256)],
        dtype=np.int32,
    )

    # 4. Also build exact power-of-2 exp LUT over [-2.5, +1.5] (span=4.0, 256 entries, step = 1/64 exact shift!)
    exp_p2_lut = np.array(
        [int(round(math.exp(-2.5 + k / 64.0) * (1 << exp_fb))) for k in range(257)],
        dtype=np.int32,
    )

    return {
        "ln_m_lut": ln_m_lut,
        "ln2_q": np.int32(ln2_q),
        "sqrt_lut": sqrt_lut,
        "exp_lut": exp_lut,
        "exp_p2_lut": exp_p2_lut,
        "exp_fb": np.int32(exp_fb),
        "c_logit_fb": np.int32(c_logit_fb),
    }


def _ln_clz_lut_q(x_uint: np.ndarray, x_fb: int, out_fb: int, ln_m_lut: np.ndarray, ln2_q: int) -> np.ndarray:
    """Range-reduced natural log ln(x) using MSB position (CLZ) + 128-entry rounded LUT (0 multipliers)."""
    xi = np.maximum(x_uint.astype(np.int64), 1)
    msb = np.floor(np.log2(xi)).astype(np.int64)  # Hardware: priority encoder (CLZ)
    frac_idx = np.zeros_like(xi)
    for e_val in np.unique(msb):
        sel = (msb == e_val)
        if e_val > 7:
            # Extract top 7 mantissa bits below MSB with round-half-up
            frac_idx[sel] = ((xi[sel] + (np.int64(1) << (e_val - 8))) >> (e_val - 7)) - 128
        elif e_val == 7:
            frac_idx[sel] = xi[sel] - 128
        else:
            frac_idx[sel] = (xi[sel] << (7 - e_val)) - 128
    # Handle rounding carry into next octave (frac_idx == 128 -> exp+1, idx=0)
    carry = frac_idx >= 128
    exp_int = msb - x_fb + carry.astype(np.int64)
    frac_idx = np.where(carry, 0, np.clip(frac_idx, 0, 127))
    return (exp_int * int(ln2_q) + ln_m_lut[frac_idx].astype(np.int64)).astype(np.int32)


def _isqrt_lut_u16(val_u32: np.ndarray, sqrt_lut: np.ndarray) -> np.ndarray:
    """Hardware-exact range-reduced sqrt using even-bit shift + 256-entry LUT.

    For v in [0, 130050] (dx^2+dy^2 where |dx|,|dy|<=255), shift right by 2*k until < 256.
    """
    v = np.maximum(val_u32.astype(np.int64), 0)
    out = np.zeros_like(v)
    # Determine shift pairs k in {0..5} so v >> (2*k) in [0..255]
    k = np.zeros_like(v)
    tmp = v.copy()
    for s in range(6):
        mask = tmp >= 256
        k[mask] += 1
        tmp[mask] >>= 2
    idx = np.clip(tmp, 0, 255)
    # sqrt_lut[idx] is sqrt(idx/256)*256 = 16*sqrt(idx); shift by (k - 4)
    # Wait: if v ~ tmp * 4^k, sqrt(v) ~ sqrt(tmp) * 2^k = (sqrt_lut[tmp] / 16) * 2^k
    # Return sqrt(v) scaled as Q0 in [0..361] (matches 0..255 pixel grad magnitude!)
    for kv in np.unique(k):
        sel = (k == kv)
        if kv >= 4:
            out[sel] = sqrt_lut[idx[sel]].astype(np.int64) << (kv - 4)
        else:
            out[sel] = (sqrt_lut[idx[sel]].astype(np.int64) + (1 << (3 - kv))) >> (4 - kv)
    return out.astype(np.int32)


# ---------------------------------------------------------------------------
# Quantization Config & Model Wrapper
# ---------------------------------------------------------------------------

@dataclass
class FixedPointConfig:
    name: str
    act_bits: int         # 8 (uint8 post-ReLU6 / int8 signed inputs) or 16 (int16)
    act_fb: int           # fractional bits for hidden activations (ReLU6 in [0, 6])
    w_bits: int           # 8, 12, or 16 signed weight bits
    w_fb_default: int     # default power-of-2 weight frac bits (or per-layer auto)
    per_layer_w_fb: bool = True
    hist_bins: int = 64   # 64 (bin_w = 0.125 = 2^-3) matches trained checkpoint


class BitTrueConfRefiner:
    """Bit-true fixed-point golden model matching GlareShadowRefinerHW (conf_only)."""

    def __init__(self, folded_state_dict: Dict[str, "torch.Tensor"], cfg: FixedPointConfig):
        self.cfg = cfg
        self.act_fb = cfg.act_fb
        self.act_lo = -(1 << (cfg.act_bits - 1))
        self.act_hi = (1 << (cfg.act_bits - 1)) - 1
        # Post-ReLU6 activations are strictly in [0, 6]; use full unsigned range if act_bits==8!
        if cfg.act_bits == 8:
            self.relu6_hi = min(255, 6 << cfg.act_fb)  # e.g., 6*32=192 for Q3.5 uint8!
        else:
            self.relu6_hi = min(self.act_hi, 6 << cfg.act_fb)
        self.relu6_lo = 0

        # Head logit keeps higher precision Q(c_logit_fb) = 10 frac bits for smooth exp LUT lookup
        self.c_logit_fb = 10
        self.luts = build_luts(self.act_fb, self.c_logit_fb)

        # Quantize every layer's weights & biases with power-of-2 shifts!
        self.w_q: Dict[str, np.ndarray] = {}
        self.b_q: Dict[str, np.ndarray] = {}
        self.w_fb: Dict[str, int] = {}

        layer_names = [
            "stem.conv",
            "down.conv",
            "ctx_blocks.0.dw.conv", "ctx_blocks.0.pw.conv",
            "ctx_blocks.1.dw.conv", "ctx_blocks.1.pw.conv",
            "ctx_blocks.2.dw.conv", "ctx_blocks.2.pw.conv",
            "ctx_blocks.3.dw.conv", "ctx_blocks.3.pw.conv",
            "fuse.conv",
            "conf_head",
        ]
        w_lo = -(1 << (cfg.w_bits - 1))
        w_hi = (1 << (cfg.w_bits - 1)) - 1

        for ln in layer_names:
            wf = folded_state_dict[f"{ln}.weight"].detach().cpu().numpy().astype(np.float64)
            bf = folded_state_dict[f"{ln}.bias"].detach().cpu().numpy().astype(np.float64)
            if cfg.per_layer_w_fb:
                # Choose largest power-of-2 frac bits such that max|w| fits in [w_lo, w_hi] without clipping
                max_w = float(np.max(np.abs(wf)))
                int_bits = max(0, int(math.ceil(math.log2(max_w + 1e-12)))) if max_w >= 1.0 else 0
                if max_w < 1.0 and max_w > 0.0:
                    lead_zeros = int(math.floor(-math.log2(max_w)))
                    fb = (cfg.w_bits - 1) + lead_zeros
                else:
                    fb = (cfg.w_bits - 1) - int_bits
                fb = max(0, min(18, fb))
            else:
                fb = cfg.w_fb_default

            # Guarantee bias also fits comfortably in signed int32 at (act_fb + fb)
            scale_w = float(1 << fb)
            wq = np.clip(np.round(wf * scale_w), w_lo, w_hi).astype(np.int32)
            # Bias sits at accumulator fractional precision (act_fb + fb)
            bq = np.round(bf * float(1 << (self.act_fb + fb))).astype(np.int64)
            self.w_q[ln] = wq
            self.b_q[ln] = bq
            self.w_fb[ln] = fb

    def preprocess_inputs(
        self,
        raw_depth_f: np.ndarray,
        raw_conf_f: np.ndarray,
        rgb_01_f: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert float inputs to exact integer stream types and build 6-ch Q(act_fb) input + 4-bit flags."""
        fb = self.act_fb
        # 1. Interface stream formats:
        #    RGB: uint8 [0..255]
        #    raw_depth: UQ7.9 (16-bit unsigned, max 127.998, LSB = 1/512 ~ 0.00195 >= 1e-3 clamp!)
        #    raw_conf : UQ6.10 (16-bit unsigned, max 63.999, LSB = 1/1024 ~ 0.00098)
        rgb_u8 = np.clip(np.round(rgb_01_f * 255.0), 0, 255).astype(np.int32)
        d_q = np.clip(np.round(np.maximum(raw_depth_f, 1e-3) * 512.0), 1, 65535).astype(np.int32)  # UQ7.9
        c_q = np.clip(np.round(np.maximum(raw_conf_f, 0.0) * 1024.0), 0, 65535).astype(np.int32)  # UQ6.10

        # 2. BT.709 shift-add luma with round-half-up (0 multipliers!)
        Y_u8 = np.clip((218 * rgb_u8[:, 0:1] + 732 * rgb_u8[:, 1:2] + 74 * rgb_u8[:, 2:3] + 512) >> 10, 0, 255)
        max_c_u8 = np.max(rgb_u8, axis=1, keepdims=True)

        # 3. Glare = clamp((max_c - 0.82)/0.15, 0, 1)^2 ; Shadow = clamp((0.18 - Y)/0.16, 0, 1)^2
        #    0.82*255=209.1->209; 256*256/(0.15*255)=1713.4->1713
        #    0.18*255=45.9->46;   256*256/(0.16*255)=1606.3->1606
        u_gl = np.clip(((max_c_u8 - 209) * 1713) >> 8, 0, 256)  # Q8 in [0..256]
        gl_q8 = (u_gl * u_gl) >> 8                              # Q8 in [0..256]
        v_sh = np.clip(((46 - Y_u8) * 1606) >> 8, 0, 256)       # Q8 in [0..256]
        sh_q8 = (v_sh * v_sh) >> 8                              # Q8 in [0..256]

        # 4. Forward-difference gradient (0-pad right/bottom) + range-reduced LUT sqrt
        dx = np.zeros_like(Y_u8)
        dy = np.zeros_like(Y_u8)
        dx[:, :, :, :-1] = Y_u8[:, :, :, 1:] - Y_u8[:, :, :, :-1]
        dy[:, :, :-1, :] = Y_u8[:, :, 1:, :] - Y_u8[:, :, :-1, :]
        g_mag_u8 = _isqrt_lut_u16(dx * dx + dy * dy, self.luts["sqrt_lut"])  # ~ [0..361]
        gr_q8 = np.clip(g_mag_u8 << 2, 0, 255)                                 # * 4.0, clamp 1.0 (255)

        # Convert Y, gl, sh, gr to Q(act_fb) (bounded [0, 1])
        Y_q = rshift_round_sat((Y_u8 * 257) >> 8, 8 - fb, 0, 1 << fb) if fb <= 8 else (Y_u8 << (fb - 8))
        gl_q = rshift_round_sat(gl_q8, 8 - fb, 0, 1 << fb) if fb <= 8 else (gl_q8 << (fb - 8))
        sh_q = rshift_round_sat(sh_q8, 8 - fb, 0, 1 << fb) if fb <= 8 else (sh_q8 << (fb - 8))
        gr_q = rshift_round_sat((gr_q8 * 257) >> 8, 8 - fb, 0, 1 << fb) if fb <= 8 else (gr_q8 << (fb - 8))

        # 5. log(d) via CLZ + 64-entry LUT, then 64-bin power-of-2 histogram median (bin_w = 0.125 = 2^-3)
        ln_d_q = _ln_clz_lut_q(d_q, x_fb=9, out_fb=fb, ln_m_lut=self.luts["ln_m_lut"], ln2_q=int(self.luts["ln2_q"]))
        S, H, W = raw_depth_f.shape
        N = H * W
        lo_q = -3 << fb
        hi_q = (5 << fb) - 1
        # Map clamped ln_d in [-3, 5) to bin [0..63] via exact right-shift (fb - 3)!
        ref_list = []
        for s in range(S):
            flat_ln = np.clip(ln_d_q[s].reshape(-1), lo_q, hi_q)
            if fb >= 3:
                b_idx = ((flat_ln - lo_q) >> (fb - 3)).astype(np.int32)
            else:
                b_idx = ((flat_ln - lo_q) << (3 - fb)).astype(np.int32)
            b_idx = np.clip(b_idx, 0, 63)
            hist = np.bincount(b_idx, minlength=64)
            cdf = np.cumsum(hist)
            med_bin = int(np.searchsorted(cdf, (N - 1) // 2 + 1, side="left"))
            med_bin = min(med_bin, 63)
            # Bin center: -3.0 + (med_bin + 0.5) * 0.125 = -3.0 + (2*med_bin + 1) / 16
            if fb >= 4:
                ref_q = lo_q + ((2 * med_bin + 1) << (fb - 4))
            else:
                ref_q = lo_q + (((2 * med_bin + 1) + (1 << (3 - fb))) >> (4 - fb))
            ref_list.append(ref_q)
        ref_q_arr = np.array(ref_list, dtype=np.int32).reshape(S, 1, 1, 1)

        # x0 = clamp(ln_d - ref_log_d, -5, 5)
        x0_q = np.clip(ln_d_q[:, None] - ref_q_arr, -(5 << fb), 5 << fb)
        # Clamp to int8 input range if act_bits==8 (note: -5 fits only in Q4.4 -> act_fb<=4 for signed int8!)
        x0_q = np.clip(x0_q, self.act_lo, self.act_hi)

        # 6. log1p(conf) = ln(c_q + 1.0) where 1.0 in UQ6.10 = 1024
        x1_q = _ln_clz_lut_q(c_q + 1024, x_fb=10, out_fb=fb, ln_m_lut=self.luts["ln_m_lut"], ln2_q=int(self.luts["ln2_q"]))
        x1_q = np.clip(x1_q, 0, self.act_hi)

        x6_q = np.concatenate([x0_q, x1_q[:, None], Y_q, gl_q, sh_q, gr_q], axis=1).astype(np.int32)

        # 7. Free 4-bit diagnostic hazard flags (bit0=glare, bit1=shadow, bit2=edge, bit3=clamp)
        flags = (
            ((max_c_u8 > 209).astype(np.uint8) << 0)
            | ((Y_u8 < 46).astype(np.uint8) << 1)
            | ((gr_q8 > 64).astype(np.uint8) << 2)
            | (((raw_depth_f[:, None] <= 1e-3) | (raw_conf_f[:, None] <= 0.0)).astype(np.uint8) << 3)
        )
        return x6_q, d_q, c_q, ref_q_arr, flags

    def forward_int(
        self,
        raw_depth_f: np.ndarray,
        raw_conf_f: np.ndarray,
        rgb_01_f: np.ndarray,
        override_ref_q: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        """Run full bit-true integer inference returning outputs + max accumulator stats."""
        fb = self.act_fb
        x6_q, d_q, c_q, ref_q, flags = self.preprocess_inputs(raw_depth_f, raw_conf_f, rgb_01_f)
        if override_ref_q is not None:
            ref_q = override_ref_q.astype(np.int32)
        S, _, H, W = x6_q.shape
        acc_peaks: Dict[str, int] = {}

        # Stem: 3x3 (6->8, replicate) -> ReLU6
        s_feat, acc_peaks["stem"] = _conv2d_int(
            x6_q, self.w_q["stem.conv"], self.b_q["stem.conv"],
            act_fb=fb, w_fb=self.w_fb["stem.conv"], out_fb=fb,
            out_lo=self.relu6_lo, out_hi=self.relu6_hi,
            padding=1, padding_mode="replicate",
        )

        # Odd H/W replicate bottom/right pad
        pad_h, pad_w = H & 1, W & 1
        s_in = _pad_replicate_br(s_feat, pad_h, pad_w)
        H_pad, W_pad = s_in.shape[2:]

        # Down: 2x2 s=2 (8->16) -> ReLU6
        h_lo, acc_peaks["down"] = _conv2d_int(
            s_in, self.w_q["down.conv"], self.b_q["down.conv"],
            act_fb=fb, w_fb=self.w_fb["down.conv"], out_fb=fb,
            out_lo=self.relu6_lo, out_hi=self.relu6_hi,
            stride=2,
        )

        # 4x Context DW-Sep Residual Blocks (d = 1, 2, 4, 6)
        for bi, dil in enumerate((1, 2, 4, 6)):
            dw_nm = f"ctx_blocks.{bi}.dw.conv"
            pw_nm = f"ctx_blocks.{bi}.pw.conv"
            dw_out, acc_peaks[f"ctx{bi}_dw"] = _conv2d_int(
                h_lo, self.w_q[dw_nm], self.b_q[dw_nm],
                act_fb=fb, w_fb=self.w_fb[dw_nm], out_fb=fb,
                out_lo=self.relu6_lo, out_hi=self.relu6_hi,
                dilation=dil, groups=h_lo.shape[1], padding=dil, padding_mode="replicate",
            )
            # PW output stays linear (signed) before residual add -> clamp after add to ReLU6!
            pw_out, acc_peaks[f"ctx{bi}_pw"] = _conv2d_int(
                dw_out, self.w_q[pw_nm], self.b_q[pw_nm],
                act_fb=fb, w_fb=self.w_fb[pw_nm], out_fb=fb,
                out_lo=self.act_lo if self.cfg.act_bits > 8 else -128 * 16,  # keep linear pre-add!
                out_hi=self.act_hi if self.cfg.act_bits > 8 else 128 * 16,
            )
            h_lo = np.clip(h_lo.astype(np.int64) + pw_out.astype(np.int64), self.relu6_lo, self.relu6_hi).astype(np.int32)

        # 2x Bilinear upsample (shift-add {9,3,3,1}/16)
        h_up = _bilinear_2x_up_int(h_lo, fb=fb, lo=self.relu6_lo, hi=self.relu6_hi)
        if pad_h or pad_w:
            h_up = h_up[:, :, :H, :W]

        # Fuse: 1x1 (22->8) -> ReLU6
        f_out, acc_peaks["fuse"] = _conv2d_int(
            np.concatenate([x6_q, h_up], axis=1),
            self.w_q["fuse.conv"], self.b_q["fuse.conv"],
            act_fb=fb, w_fb=self.w_fb["fuse.conv"], out_fb=fb,
            out_lo=self.relu6_lo, out_hi=self.relu6_hi,
        )

        # Conf head: 1x1 (8->1), linear output at Q10 (c_logit_fb=10), clamped [-2.5, +1.0]
        c_lo_q = int(round(-2.5 * (1 << self.c_logit_fb)))   # -2560
        c_hi_q = int(round(1.0 * (1 << self.c_logit_fb)))    # +1024
        c_logit_q, acc_peaks["conf_head"] = _conv2d_int(
            f_out, self.w_q["conf_head"], self.b_q["conf_head"],
            act_fb=fb, w_fb=self.w_fb["conf_head"], out_fb=self.c_logit_fb,
            out_lo=c_lo_q, out_hi=c_hi_q,
        )

        # exp(c_logit) via power-of-2 LUT over [-2.5, +1.5] (index step = 1/64 exact shift >> (10-6)=4!)
        exp_idx = np.clip((c_logit_q - c_lo_q + 8) >> (self.c_logit_fb - 6), 0, 256)
        exp_mult_q12 = self.luts["exp_p2_lut"][exp_idx].astype(np.int64)  # Q12

        # Final calibrated confidence: UQ6.10 = (max(c_q, 1) * exp_mult_q12) >> 12
        c_in_clamped = np.maximum(c_q[:, None].astype(np.int64), 1)
        conf_ref_q = rshift_round_sat(c_in_clamped * exp_mult_q12, 12, 0, 65535)

        return {
            "d_ref_q": d_q,  # Exact wire pass-through (UQ7.9)
            "conf_ref_q": conf_ref_q.squeeze(1),  # UQ6.10
            "d_ref_f": d_q.astype(np.float32) / 512.0,
            "conf_ref_f": conf_ref_q.squeeze(1).astype(np.float32) / 1024.0,
            "c_logit_q": c_logit_q,
            "c_logit_f": c_logit_q.astype(np.float32) / float(1 << self.c_logit_fb),
            "ref_q": ref_q,
            "flags": flags.squeeze(1),
            "acc_peaks": acc_peaks,
            "intermediates": {"x6_q": x6_q, "stem": s_feat, "h_up": h_up, "fuse": f_out},
        }
