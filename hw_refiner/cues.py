"""Unified BT.709 illumination cues, eval masks, and streaming depth reference.

All constants here are shared across training, evaluation, Option 4 analytic
baseline, and the future Phase 3 bit-true fixed-point golden model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Standardized BT.709 coefficients (sum = 1.0 in float; 218+732+74 = 1024 exact in Q0.10)
BT709_R, BT709_G, BT709_B = 0.2126, 0.7152, 0.0722
BT709_R_Q10, BT709_G_Q10, BT709_B_Q10 = 218, 732, 74

# Standardized harsh-lighting cue thresholds
GLARE_THRESH = 0.82
GLARE_SPAN = 0.15
SHADOW_THRESH = 0.18
SHADOW_SPAN = 0.16
GRAD_SCALE = 4.0

# Evaluation mask thresholds (unified BT.709, plus core thresholds for legacy Step 6 parity)
EVAL_MID_LO = 0.22
EVAL_MID_HI = 0.75
EVAL_SH_STRICT = 0.12
EVAL_GL_STRICT = 0.85


def bt709_luma(rgb_01: torch.Tensor) -> torch.Tensor:
    """Compute BT.709 luma Y in [0, 1] from (S, 3, H, W) tensor."""
    return (
        BT709_R * rgb_01[:, 0:1]
        + BT709_G * rgb_01[:, 1:2]
        + BT709_B * rgb_01[:, 2:3]
    )


def bt709_luma_u8_shift(rgb_u8: torch.Tensor) -> torch.Tensor:
    """Hardware-exact integer shift-add BT.709 luma on uint8 RGB (0 multipliers).

    Uses (218*R + 732*G + 74*B) >> 10 -> integer in [0, 255].
    """
    r = rgb_u8[:, 0:1].to(torch.int32)
    g = rgb_u8[:, 1:2].to(torch.int32)
    b = rgb_u8[:, 2:3].to(torch.int32)
    return ((BT709_R_Q10 * r + BT709_G_Q10 * g + BT709_B_Q10 * b) >> 10).clamp(0, 255)


def compute_illumination_cues(rgb_01: torch.Tensor):
    """Return (Y, glare, shadow, grad), each (S, 1, H, W) in [0, 1].

    Matches v1 infer_da3_adapted.py cue equations identically:
      - glare  = clamp((max(R,G,B) - 0.82) / 0.15, 0, 1)^2
      - shadow = clamp((0.18 - Y) / 0.16, 0, 1)^2
      - grad   = clamp(sqrt(dx^2 + dy^2 + 1e-8) * 4.0, 0, 1), forward diff, 0-pad right/bottom
    """
    Y = bt709_luma(rgb_01)
    max_c = rgb_01.max(dim=1, keepdim=True).values
    glare = torch.clamp((max_c - GLARE_THRESH) / GLARE_SPAN, 0.0, 1.0) ** 2
    shadow = torch.clamp((SHADOW_THRESH - Y) / SHADOW_SPAN, 0.0, 1.0) ** 2
    dx = F.pad(Y[:, :, :, 1:] - Y[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(Y[:, :, 1:, :] - Y[:, :, :-1, :], (0, 0, 0, 1))
    grad = torch.clamp(torch.sqrt(dx * dx + dy * dy + 1e-8) * GRAD_SCALE, 0.0, 1.0)
    return Y, glare, shadow, grad


def compute_cue_envelope(
    glare: torch.Tensor,
    shadow: torch.Tensor,
    kernel_size: int = 9,
) -> torch.Tensor:
    """Spatial dilation envelope of max(glare, shadow) for cue-gated depth residual.

    kernel_size=9 (pad=4) guarantees exact 0.0 depth modification on clean pixels
    more than 4 px away from any glare or shadow cue.
    """
    pad = kernel_size // 2
    return F.max_pool2d(
        torch.maximum(glare, shadow), kernel_size=kernel_size, stride=1, padding=pad
    ).clamp(0.0, 1.0)


def compute_eval_masks(rgb_01: torch.Tensor, strict: bool = False):
    """Return boolean masks (sh_m, gl_m, mid_m, harsh_m) of shape (S, H, W) using BT.709."""
    Y = bt709_luma(rgb_01).squeeze(1)
    max_c = rgb_01.max(dim=1).values
    if strict:
        sh_m = Y < EVAL_SH_STRICT
        gl_m = max_c > EVAL_GL_STRICT
        mid_m = (Y >= 0.20) & (Y <= EVAL_MID_HI) & (~gl_m)
    else:
        sh_m = Y < SHADOW_THRESH
        gl_m = max_c > GLARE_THRESH
        mid_m = (Y >= EVAL_MID_LO) & (Y <= EVAL_MID_HI) & (~gl_m)
    return sh_m, gl_m, mid_m, (sh_m | gl_m)


def log_depth_hist_median(
    log_d: torch.Tensor,
    lo: float = -3.0,
    hi: float = 5.0,
    n_bins: int = 64,
) -> torch.Tensor:
    """Streaming-friendly per-view approximate median via fixed-bin histogram.

    Default lo=-3.0, hi=5.0, n_bins=64 gives bin_w = 8/64 = 0.125 = 2^-3
    (exact power-of-two shift indexing in RTL, 256 bytes LUTRAM, zero sorting).

    Args:
        log_d: (S, 1, H, W) or (S, H, W) float tensor.
    Returns:
        ref: (S, 1, 1, 1) approximate median log-depth per view.
    """
    if log_d.ndim == 4:
        flat = log_d.flatten(1)
    elif log_d.ndim == 3:
        flat = log_d.flatten(1)
    else:
        raise ValueError(f"Expected 3D or 4D log_d, got shape {tuple(log_d.shape)}")

    S, N = flat.shape
    inv_w = float(n_bins) / (hi - lo)
    bin_w = (hi - lo) / float(n_bins)
    # Clamp & map to integer bin [0, n_bins - 1] (floor mimics right-shift in RTL)
    idx = torch.floor((flat.clamp(lo, hi - 1e-6) - lo) * inv_w).to(torch.int64)
    idx = idx.clamp(0, n_bins - 1)

    target = (N - 1) // 2  # Matches torch.median lower-median convention for even N
    refs = []
    for s in range(S):
        hist = torch.bincount(idx[s], minlength=n_bins)
        cdf = torch.cumsum(hist, dim=0)
        med_bin = int(torch.searchsorted(cdf, target + 1, right=False).item())
        med_bin = min(med_bin, n_bins - 1)
        refs.append(lo + (med_bin + 0.5) * bin_w)
    return torch.tensor(refs, device=log_d.device, dtype=log_d.dtype).view(S, 1, 1, 1)
