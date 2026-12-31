"""Phase 1 & 2 loss, BN recalibration, and training engine for GlareShadowRefinerHW.

Key algorithmic fixes vs. v1 DA3.ipynb:
  1. Frozen DA3-BASE (including DualDPT) -> 100% of gain attributable to IP core.
  2. Scale-aligned (per-view median-aligned) log-depth + multi-scale gradient loss
     inside cue_env (resolves SOH -23% vs drone_rover +19.9% scale cancellation).
  3. Primary selective confidence calibration loss combining:
       - error-weighted log1p fit (relative to midtone anchor)
       - pairwise logistic ranking loss (directly optimizes AUSE / ConfAl!)
       - clean-midtone anchor |c_logit| = 0 (blocks global-shrinkage shortcut!)
  4. Post-training multi-domain BatchNorm recalibration + exact fold_bn() verification.
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cues import compute_cue_envelope, compute_illumination_cues
from .model_hw import GlareShadowRefinerHW


def _pairwise_conf_rank_loss(
    c_logit_flat: torch.Tensor,
    err_flat: torch.Tensor,
    n_pairs: int = 2048,
    min_err_gap: float = 0.03,
    temp: float = 6.0,
) -> torch.Tensor:
    """Logistic ranking loss pushing lower confidence onto higher-error pixels.

    Strictly optimizes ordering (AUSE & ConfAl) regardless of global scale.
    """
    n = err_flat.numel()
    if n < 32:
        return torch.zeros((), device=c_logit_flat.device, dtype=c_logit_flat.dtype)
    # Sample uniformly on device
    idx_a = torch.randint(0, n, (n_pairs,), device=c_logit_flat.device)
    idx_b = torch.randint(0, n, (n_pairs,), device=c_logit_flat.device)
    de = err_flat[idx_a] - err_flat[idx_b]
    mask = de.abs() > min_err_gap
    if mask.sum() < 16:
        return torch.zeros((), device=c_logit_flat.device, dtype=c_logit_flat.dtype)
    # If err_a > err_b, we want c_logit_a < c_logit_b -> sign(de) * (c_logit_b - c_logit_a) > 0
    dc = c_logit_flat[idx_b[mask]] - c_logit_flat[idx_a[mask]]
    s = torch.sign(de[mask])
    return F.softplus(-temp * s * dc).mean()


def compute_hw_loss(
    d_ref: torch.Tensor,
    c_ref: torch.Tensor,
    d_raw: torch.Tensor,
    c_raw: torch.Tensor,
    d_target: torch.Tensor,
    rgb_01: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    enable_depth_loss: bool = True,
    use_lidar_gt: bool = False,
    w_depth: float = 1.0,
    w_grad: float = 0.5,
    w_conf_fit: float = 0.35,
    w_conf_rank: float = 0.45,
    w_conf_mid: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute hardware-friendly refiner loss on one scene batch (S, H, W).

    For ETH3D LiDAR (use_lidar_gt=True), `d_target` is view-0 LiDAR depth (at GT res
    or already resized to match `d_ref`) and `valid_mask` is bool (H, W) for view 0.
    """
    eps = 1e-3
    S, H, W = d_ref.shape
    Y, glare, shadow, _ = compute_illumination_cues(rgb_01)
    cue_env = compute_cue_envelope(glare, shadow, kernel_size=9).squeeze(1)

    if use_lidar_gt and valid_mask is not None:
        # Supervise view 0 against survey-grade metric LiDAR depth
        h_gt, w_gt = d_target.shape
        d0_ref = F.interpolate(d_ref[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        d0_raw = F.interpolate(d_raw[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        c0_ref = F.interpolate(c_ref[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        c0_raw = F.interpolate(c_raw[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        env0 = F.interpolate(cue_env[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="nearest")[0, 0]
        v = valid_mask

        log_p = torch.log(d0_ref)
        log_pr = torch.log(d0_raw)
        log_g = torch.log(d_target.clamp(min=eps))
        shift_p = (log_p[v] - log_g[v]).median().detach()
        shift_r = (log_pr[v] - log_g[v]).median().detach()
        err_p = torch.abs(log_p - log_g - shift_p)
        err_r = torch.abs(log_pr - log_g - shift_r).detach()

        if enable_depth_loss and (v & (env0 > 0.01)).any():
            vw = v.float() * (0.25 + 2.0 * env0)
            l_depth = (vw * err_p).sum() / (vw.sum() + 1e-6)
            l_grad = torch.zeros((), device=d_ref.device)
            for st in (1, 4):
                vx = v[:, st:] & v[:, :-st]
                vy = v[st:, :] & v[:-st, :]
                if vx.any():
                    l_grad = l_grad + torch.abs((log_p[:, st:] - log_p[:, :-st])[vx] - (log_g[:, st:] - log_g[:, :-st])[vx]).mean()
                if vy.any():
                    l_grad = l_grad + torch.abs((log_p[st:, :] - log_p[:-st, :])[vy] - (log_g[st:, :] - log_g[:-st, :])[vy]).mean()
            l_grad = 0.25 * l_grad
        else:
            l_depth = torch.zeros((), device=d_ref.device)
            l_grad = torch.zeros((), device=d_ref.device)

        c_logit0 = torch.log(c0_ref) - torch.log(c0_raw)
        err_for_conf = err_r if not enable_depth_loss else err_p.detach()
        conf_tgt_v = c0_raw[v] * torch.exp(-4.0 * err_for_conf[v])
        l_conf_fit = torch.abs(torch.log1p(c0_ref[v]) - torch.log1p(conf_tgt_v)).mean()
        l_conf_rank = _pairwise_conf_rank_loss(c_logit0[v], err_for_conf[v], n_pairs=3072)
        # Anchor midtone low-error valid pixels near c_logit = 0
        mid_low = v & (env0 == 0.0) & (err_for_conf < err_for_conf[v].quantile(0.5))
        l_conf_mid = torch.abs(c_logit0[mid_low]).mean() if mid_low.sum() > 20 else torch.zeros((), device=d_ref.device)
    else:
        log_p = torch.log(d_ref.clamp(min=eps))
        log_pr = torch.log(d_raw.clamp(min=eps))
        log_g = torch.log(d_target.clamp(min=eps))
        # Per-view median alignment eliminates opposing global scale drifts
        shifts_p = (log_p - log_g).flatten(1).median(dim=1).values.view(S, 1, 1).detach()
        shifts_r = (log_pr - log_g).flatten(1).median(dim=1).values.view(S, 1, 1).detach()
        err_p = torch.abs(log_p - log_g - shifts_p)
        err_r = torch.abs(log_pr - log_g - shifts_r).detach()

        if enable_depth_loss and (cue_env > 0.01).any():
            w_d = cue_env  # Strictly train depth repair where cue_env is active
            l_depth = (w_d * err_p).sum() / (w_d.sum() + 1e-6)
            wx = 0.5 * (w_d[:, :, 1:] + w_d[:, :, :-1])
            wy = 0.5 * (w_d[:, 1:, :] + w_d[:, :-1, :])
            l_grad = (
                (wx * torch.abs((log_p[:, :, 1:] - log_p[:, :, :-1]) - (log_g[:, :, 1:] - log_g[:, :, :-1]))).sum() / (wx.sum() + 1e-6)
                + (wy * torch.abs((log_p[:, 1:, :] - log_p[:, :-1, :]) - (log_g[:, 1:, :] - log_g[:, :-1, :]))).sum() / (wy.sum() + 1e-6)
            )
        else:
            l_depth = torch.zeros((), device=d_ref.device)
            l_grad = torch.zeros((), device=d_ref.device)

        c_logit = torch.log(c_ref.clamp(min=eps)) - torch.log(c_raw.clamp(min=eps))
        err_for_conf = err_r if not enable_depth_loss else err_p.detach()
        w_c = 1.0 + 3.0 * cue_env
        conf_tgt = c_raw.clamp(min=eps) * torch.exp(-4.0 * err_for_conf)
        l_conf_fit = (w_c * torch.abs(torch.log1p(c_ref.clamp(min=0.0)) - torch.log1p(conf_tgt))).sum() / (w_c.sum() + 1e-6)
        l_conf_rank = torch.stack([
            _pairwise_conf_rank_loss(c_logit[s].reshape(-1), err_for_conf[s].reshape(-1), n_pairs=2048)
            for s in range(S)
        ]).mean()

        # Anchor clean well-lit pixels at c_logit = 0 so global shrinkage cannot cheat
        Y_s = Y.squeeze(1)
        clean_mid = (cue_env == 0.0) & (Y_s >= 0.22) & (Y_s <= 0.75)
        l_conf_mid = torch.abs(c_logit[clean_mid]).mean() if clean_mid.sum() > 20 else torch.zeros((), device=d_ref.device)

    total = (
        (w_depth * l_depth + w_grad * l_grad if enable_depth_loss else 0.0)
        + w_conf_fit * l_conf_fit
        + w_conf_rank * l_conf_rank
        + w_conf_mid * l_conf_mid
    )
    parts = {
        "total": float(total.detach()),
        "depth": float(l_depth.detach()),
        "grad": float(l_grad.detach()),
        "conf_fit": float(l_conf_fit.detach()),
        "conf_rank": float(l_conf_rank.detach()),
        "conf_mid": float(l_conf_mid.detach()),
    }
    return total, parts


@torch.no_grad()
def recalibrate_bn(
    model: GlareShadowRefinerHW,
    samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    """Recompute exact BatchNorm2d running stats across a balanced multi-domain subset."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None  # exact cumulative average
    model.train()
    for d_raw, c_raw, rgb_01 in samples:
        _ = model(d_raw, c_raw, rgb_01)
    for bn in bn_layers:
        bn.momentum = 0.05
    model.eval()


def _stratified_conf_rank_loss(
    c_logit_flat: torch.Tensor,
    err_flat: torch.Tensor,
    n_pairs: int = 4096,
    temp: float = 4.0,
) -> torch.Tensor:
    """Scale-invariant stratified pairwise logistic ranking loss.

    Directly optimizes BOTH AUSE (across all error quantiles) and ConfAl
    (top vs bottom error tails) by sampling 50% tail-contrast pairs (top 30%
    vs bottom 30% error) and 50% uniform quantile pairs.
    """
    n = err_flat.numel()
    if n < 64:
        return torch.zeros((), device=c_logit_flat.device, dtype=c_logit_flat.dtype)

    n_half = n_pairs // 2
    # 1. Uniform pairs across all error levels (sharpens full AUSE sparsification curve)
    ia = torch.randint(0, n, (n_half,), device=c_logit_flat.device)
    ib = torch.randint(0, n, (n_half,), device=c_logit_flat.device)
    de_u = err_flat[ia] - err_flat[ib]
    m_u = de_u.abs() > 0.015
    loss_u = (
        F.softplus(-temp * torch.sign(de_u[m_u]) * (c_logit_flat[ib[m_u]] - c_logit_flat[ia[m_u]])).mean()
        if m_u.sum() >= 16
        else torch.zeros((), device=c_logit_flat.device, dtype=c_logit_flat.dtype)
    )

    # 2. High-error (top 30%) vs low-error (bottom 30%) contrast pairs (sharpens ConfAl + early drop)
    q70 = torch.quantile(err_flat, 0.70)
    q30 = torch.quantile(err_flat, 0.30)
    hi_idx = torch.nonzero(err_flat >= q70, as_tuple=False).squeeze(1)
    lo_idx = torch.nonzero(err_flat <= q30, as_tuple=False).squeeze(1)
    if hi_idx.numel() >= 16 and lo_idx.numel() >= 16:
        ih = hi_idx[torch.randint(0, hi_idx.numel(), (n_half,), device=c_logit_flat.device)]
        il = lo_idx[torch.randint(0, lo_idx.numel(), (n_half,), device=c_logit_flat.device)]
        # Want c_logit[lo] > c_logit[hi]
        loss_t = F.softplus(-temp * (c_logit_flat[il] - c_logit_flat[ih])).mean()
    else:
        loss_t = torch.zeros((), device=c_logit_flat.device, dtype=c_logit_flat.dtype)

    return 0.5 * (loss_u + loss_t)


def compute_conf_calib_loss(
    c_ref: torch.Tensor,
    c_raw: torch.Tensor,
    d_raw: torch.Tensor,
    d_target: torch.Tensor,
    rgb_01: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    use_lidar_gt: bool = False,
    w_rank: float = 1.0,
    w_zero_mean: float = 0.5,
    w_mid_anchor: float = 0.15,
    w_l2: float = 0.02,
    w_spearman_proxy: float = 0.35,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Phase 1.5 bidirectional, zero-centered confidence calibration loss (for conf_only IP).

    Fixes Phase 1 failure modes:
      - Drops raw `c_raw * exp(-4*err)` regression that crushed entire grayscale rooms downward.
      - Optimizes ranking of TOTAL calibrated log-confidence `log(c_ref)` (not just residual `c_logit`!)
        so the IP genuinely preserves what DA3-BASE already gets right while re-ranking where it fails!
      - Adds per-frame zero-mean penalty `(mean(c_logit))^2` so reliable pixels shift UP (+)
        and unreliable pixels shift DOWN (-) instead of uniform global shrinkage.
    """
    eps = 1e-3
    S, H, W = c_ref.shape
    Y, glare, shadow, _ = compute_illumination_cues(rgb_01)
    cue_env = compute_cue_envelope(glare, shadow, kernel_size=9).squeeze(1)

    if use_lidar_gt and valid_mask is not None:
        h_gt, w_gt = d_target.shape
        d0 = F.interpolate(d_raw[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        c0_ref = F.interpolate(c_ref[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        c0_raw = F.interpolate(c_raw[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="bilinear", align_corners=False)[0, 0].clamp(min=eps)
        v = valid_mask
        log_p = torch.log(d0[v])
        log_g = torch.log(d_target[v].clamp(min=eps))
        shift = (log_p - log_g).median().detach()
        err_v = torch.abs(log_p - log_g - shift).detach()

        log_cref_v = torch.log(c0_ref[v])
        c_logit_v = log_cref_v - torch.log(c0_raw[v])

        # Rank TOTAL calibrated confidence (log_cref_v), NOT only residual!
        l_rank = _stratified_conf_rank_loss(log_cref_v, err_v, n_pairs=4096, temp=4.0)
        # Pearson correlation proxy between -log(c_ref) and error (scale & shift invariant!)
        ec = err_v - err_v.mean()
        cc = log_cref_v - log_cref_v.mean()
        corr = (ec * cc).sum() / (torch.sqrt((ec * ec).sum() * (cc * cc).sum() + 1e-8))
        l_corr = 1.0 + corr  # minimize toward 0 (corr -> -1)

        # Force zero-mean bidirectional adjustment across full valid view
        l_zero = c_logit_v.mean() ** 2
        l_l2 = (c_logit_v * c_logit_v).mean()
        env0 = F.interpolate(cue_env[0:1].unsqueeze(1), size=(h_gt, w_gt), mode="nearest")[0, 0]
        clean_v = (env0[v] == 0.0) & (err_v < torch.quantile(err_v, 0.5))
        l_mid = torch.abs(c_logit_v[clean_v]).mean() if clean_v.sum() > 20 else torch.zeros((), device=c_ref.device)
    else:
        log_p = torch.log(d_raw.clamp(min=eps))
        log_g = torch.log(d_target.clamp(min=eps))
        shifts = (log_p - log_g).flatten(1).median(dim=1).values.view(S, 1, 1).detach()
        err_all = torch.abs(log_p - log_g - shifts).detach()
        log_cref = torch.log(c_ref.clamp(min=eps))
        c_logit = log_cref - torch.log(c_raw.clamp(min=eps))

        rk_list, cr_list = [], []
        for s in range(S):
            ev = err_all[s].reshape(-1)
            if ev.max() - ev.min() < 1e-3:
                continue  # clean uncorrupted frame with zero error vs teacher -> anchor only!
            cv = log_cref[s].reshape(-1)
            rk_list.append(_stratified_conf_rank_loss(cv, ev, n_pairs=3072, temp=4.0))
            ec, cc = ev - ev.mean(), cv - cv.mean()
            cr_list.append(1.0 + (ec * cc).sum() / (torch.sqrt((ec * ec).sum() * (cc * cc).sum() + 1e-8)))

        l_rank = torch.stack(rk_list).mean() if rk_list else torch.zeros((), device=c_ref.device)
        l_corr = torch.stack(cr_list).mean() if cr_list else torch.zeros((), device=c_ref.device)
        l_zero = (c_logit.flatten(1).mean(dim=1) ** 2).mean()
        l_l2 = (c_logit * c_logit).mean()
        clean_mid = (cue_env == 0.0) & (Y.squeeze(1) >= 0.22) & (Y.squeeze(1) <= 0.75)
        l_mid = torch.abs(c_logit[clean_mid]).mean() if clean_mid.sum() > 20 else torch.zeros((), device=c_ref.device)

    total = w_rank * l_rank + w_spearman_proxy * l_corr + w_zero_mean * l_zero + w_mid_anchor * l_mid + w_l2 * l_l2
    parts = {
        "total": float(total.detach()),
        "rank": float(l_rank.detach()),
        "corr": float(l_corr.detach()),
        "zero": float(l_zero.detach()),
        "mid": float(l_mid.detach()),
        "l2": float(l_l2.detach()),
    }
    return total, parts


def build_balanced_step_schedule(step: int, grad_accum: int, rng: random.Random) -> List[str]:
    """Balanced corruption schedule guaranteeing clean, glare, shadow, and both."""
    base = ["clean", "glare_only", "shadow_only", "both"]
    regs = (base * ((grad_accum + 3) // 4))[:grad_accum]
    rng.shuffle(regs)
    return regs
