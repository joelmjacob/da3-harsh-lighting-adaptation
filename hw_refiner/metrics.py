"""Unified evaluation metrics (BT.709, ConfAl, scale-invariant AUSE) & ETH3D I/O."""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .cues import compute_cue_envelope, compute_eval_masks, compute_illumination_cues


def read_pfm(path: str) -> np.ndarray:
    """Read Middlebury/ETH3D PFM disparity file."""
    with open(path, "rb") as f:
        hdr = f.readline().decode("ascii").rstrip()
        assert hdr in ("Pf", "PF"), f"Invalid PFM header: {hdr}"
        w, h = map(int, f.readline().decode("ascii").strip().split())
        scale = float(f.readline().decode("ascii").strip())
        dtype = "<f4" if scale < 0 else ">f4"
        data = np.fromfile(f, dtype=dtype)
    arr = data.reshape((h, w)) if hdr == "Pf" else data.reshape((h, w, 3))
    return np.flipud(arr).copy()


def parse_eth3d_calib(path: str) -> Tuple[float, float, float, str]:
    """Parse ETH3D/Middlebury v3 calib.txt -> (fx, doffs, baseline_m, raw_txt)."""
    txt = open(path, "r", encoding="utf-8").read()
    m_c = re.search(r"cam0=\[([^\]]+)\]", txt)
    m_d = re.search(r"doffs=([-\d.eE+]+)", txt)
    m_b = re.search(r"baseline=([-\d.eE+]+)", txt)
    fx = float(m_c.group(1).replace(";", " ").split()[0])
    doffs = float(m_d.group(1)) if m_d else 0.0
    baseline_raw = float(m_b.group(1))
    baseline_m = baseline_raw / 1000.0 if baseline_raw > 2.0 else baseline_raw
    return fx, doffs, baseline_m, txt.strip()


def median_align_per_view(dp: torch.Tensor, dg: torch.Tensor):
    al, ratios = [], []
    for s in range(dp.shape[0]):
        mp = dp[s].float().clamp(min=1e-3).flatten().median()
        mg = dg[s].float().clamp(min=1e-3).flatten().median()
        ratios.append(float((mp / mg).item()))
        al.append((dp[s].float() * (mg / mp)).clamp(min=1e-3))
    return torch.stack(al, dim=0), ratios


def affine_align_per_view(dp: torch.Tensor, dg: torch.Tensor) -> torch.Tensor:
    al = []
    for s in range(dp.shape[0]):
        p = dp[s].float().clamp(min=1e-3).reshape(-1)
        g = dg[s].float().clamp(min=1e-3).reshape(-1)
        mp, mg = p.mean(), g.mean()
        pc, gc = p - mp, g - mg
        vp = (pc * pc).mean()
        if vp < 1e-8:
            al.append((dp[s].float() + (mg - mp)).clamp(min=1e-3))
        else:
            a = (pc * gc).mean().div(vp).clamp(0.05, 20.0)
            al.append((a * dp[s].float() + (mg - a * mp)).clamp(min=1e-3))
    return torch.stack(al, dim=0)


def conf_hi_lo_safe(err_np: np.ndarray, conf_np: np.ndarray) -> Optional[float]:
    """Ratio mean(conf[top 20% err]) / mean(conf[bottom 20% err]). Lower is better."""
    le = err_np.reshape(-1)
    cf = conf_np.reshape(-1)
    if le.size < 20:
        return None
    q80, q20 = np.quantile(le, 0.8), np.quantile(le, 0.2)
    if q80 - q20 < 1e-5:
        return None
    return float(cf[le >= q80].mean() / (cf[le <= q20].mean() + 1e-6))


_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


def compute_ause(err_np: np.ndarray, conf_np: np.ndarray, n_steps: int = 50) -> Optional[float]:
    """Area Under Sparsification Error (scale-invariant uncertainty ranking metric).

    Strictly invariant to multiplying `conf` by any positive constant k > 0, so a
    model cannot game it by uniformly lowering confidence everywhere.
    Lower is better (0.0 = oracle ranking).
    """
    e = np.asarray(err_np, dtype=np.float64).reshape(-1)
    c = np.asarray(conf_np, dtype=np.float64).reshape(-1)
    ok = np.isfinite(e) & np.isfinite(c)
    e, c = e[ok], c[ok]
    if e.size < 100:
        return None
    base_err = float(e.mean())
    if base_err < 1e-7:
        return None

    # Handle constant confidence fairly (deterministic random-free average = flat curve)
    if float(c.max() - c.min()) < 1e-12:
        e_oracle = np.sort(e)
        fracs = np.linspace(0.0, 0.98, n_steps)
        s_oracle = []
        for f in fracs:
            keep = max(1, int(round((1.0 - f) * e.size)))
            s_oracle.append(e_oracle[:keep].mean() / base_err)
        s_pred = np.ones_like(fracs)
        return float(_TRAPEZOID(s_pred - np.asarray(s_oracle), fracs))

    # Subsample deterministically for very large maps so evaluation stays fast
    if e.size > 150_000:
        step = max(1, e.size // 150_000)
        e, c = e[::step], c[::step]

    order_pred = np.argsort(c, kind="mergesort")      # ascending conf -> drop lowest conf first
    order_orac = np.argsort(-e, kind="mergesort")     # descending err -> drop highest err first
    e_pred_asc = e[order_pred]
    e_orac_desc = e[order_orac]

    # Prefix sums give exact suffix means in O(N)
    cs_pred = np.concatenate([[0.0], np.cumsum(e_pred_asc)])
    cs_orac = np.concatenate([[0.0], np.cumsum(e_orac_desc)])
    tot = float(cs_pred[-1])
    N = e.size
    fracs = np.linspace(0.0, 0.98, n_steps)
    s_pred, s_orac = [], []
    for f in fracs:
        drop = min(N - 1, int(round(f * N)))
        rem = N - drop
        s_pred.append(((tot - cs_pred[drop]) / rem) / base_err)
        s_orac.append(((tot - cs_orac[drop]) / rem) / base_err)
    return float(_TRAPEZOID(np.asarray(s_pred) - np.asarray(s_orac), fracs))


def eval_lidar_row(
    z_pred_np: np.ndarray,
    c_pred_np: np.ndarray,
    z_gt: np.ndarray,
    valid: np.ndarray,
    rgb0_01: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[float]]:
    """Compute ETH3D LiDAR metric row including ConfAl and scale-invariant AUSE."""
    zp = np.clip(z_pred_np[valid], 1e-3, None)
    zg = z_gt[valid]
    cp = c_pred_np[valid]
    scale = float(np.median(zg) / np.median(zp))
    za = zp * scale
    absrel = float(np.mean(np.abs(za - zg) / zg))
    rmse = float(np.sqrt(np.mean((za - zg) ** 2)))
    ratio = np.maximum(za / zg, zg / za)
    d1 = float(np.mean(ratio < 1.25) * 100.0)
    log_err = np.abs(np.log(za) - np.log(zg))
    out: Dict[str, Optional[float]] = {
        "absrel": absrel,
        "d1_pct": d1,
        "rmse_m": rmse,
        "conf_al": conf_hi_lo_safe(log_err, cp),
        "ause": compute_ause(log_err, cp),
    }
    if rgb0_01 is not None:
        # Optional illumination-stratified AbsRel (at GT resolution if matched)
        if tuple(rgb0_01.shape[-2:]) == tuple(z_gt.shape):
            sh_m, gl_m, mid_m, _ = compute_eval_masks(rgb0_01.unsqueeze(0))
            sh_v = sh_m[0].cpu().numpy()[valid]
            gl_v = gl_m[0].cpu().numpy()[valid]
            mid_v = mid_m[0].cpu().numpy()[valid]
            rel_pix = np.abs(za - zg) / zg
            out["absrel_sh"] = float(rel_pix[sh_v].mean()) if sh_v.sum() > 50 else None
            out["absrel_gl"] = float(rel_pix[gl_v].mean()) if gl_v.sum() > 50 else None
            out["absrel_mid"] = float(rel_pix[mid_v].mean()) if mid_v.sum() > 50 else None
    return out


def eval_real_unpaired_stats(
    d_mod: torch.Tensor,
    c_mod: torch.Tensor,
    d_froz: torch.Tensor,
    rgb_01: torch.Tensor,
    strict: bool = False,
    env_kernel: int = 9,
) -> Dict[str, Optional[float]]:
    """Unified BT.709 real unpaired evaluation (plus clean-outside-cue_env drift check)."""
    sh_m, gl_m, mid_m, harsh_m = compute_eval_masks(rgb_01, strict=strict)
    _, gl_c, sh_c, _ = compute_illumination_cues(rgb_01)
    cue_env = compute_cue_envelope(gl_c, sh_c, kernel_size=env_kernel).squeeze(1)
    outside_env = (cue_env == 0.0)

    dm = d_mod.float().clamp(min=1e-3)
    df = d_froz.float().clamp(min=1e-3)
    cm = c_mod.float().clamp(min=1e-3)
    ldm, ldf = torch.log(dm), torch.log(df)
    diff = torch.abs(ldm - ldf)

    std_ratio = float(ldm.std() / ldf.std().clamp(min=1e-6))
    mid_diff = float(diff[mid_m].mean()) if mid_m.sum() > 50 else None
    harsh_diff = float(diff[harsh_m].mean()) if harsh_m.sum() > 50 else None
    outside_diff = float(diff[outside_env].max()) if outside_env.any() else 0.0

    conf_sh_mid, conf_gl_mid = None, None
    if mid_m.sum() > 50:
        c_mid = float(cm[mid_m].mean())
        if sh_m.sum() > 50:
            conf_sh_mid = float(cm[sh_m].mean()) / max(c_mid, 1e-6)
        if gl_m.sum() > 50:
            conf_gl_mid = float(cm[gl_m].mean()) / max(c_mid, 1e-6)

    return {
        "std_ratio": std_ratio,
        "mid_diff": mid_diff,
        "harsh_diff": harsh_diff,
        "outside_env_max_drift": outside_diff,
        "conf_sh_mid": conf_sh_mid,
        "conf_gl_mid": conf_gl_mid,
    }


def eval_synthetic_pair(
    d_pred: torch.Tensor,
    c_pred: torch.Tensor,
    d_gt: torch.Tensor,
    d_froz_corr: Optional[torch.Tensor] = None,
    rgb_01: Optional[torch.Tensor] = None,
    env_kernel: int = 9,
) -> Dict[str, Optional[float]]:
    """Evaluate predictions against clean teacher depth (supports U, MedAl, AffAl, ConfAl, AUSE)."""
    dp = d_pred.float().clamp(min=1e-3)
    dg = d_gt.float().clamp(min=1e-3)
    cp = c_pred.float().clamp(min=1e-3)
    dm, rr = median_align_per_view(dp, dg)
    da = affine_align_per_view(dp, dg)
    log_err = torch.abs(torch.log(dm) - torch.log(dg)).cpu().numpy()
    cp_np = cp.cpu().numpy()
    res: Dict[str, Optional[float]] = {
        "u": float((torch.abs(dp - dg) / dg).mean()),
        "med_al": float((torch.abs(dm - dg) / dg).mean()),
        "aff_al": float((torch.abs(da - dg) / dg).mean()),
        "scale_ratio": float(np.mean(rr)),
        "conf_al": conf_hi_lo_safe(log_err, cp_np),
        "ause": compute_ause(log_err, cp_np),
    }
    if d_froz_corr is not None and rgb_01 is not None:
        _, gl_c, sh_c, _ = compute_illumination_cues(rgb_01)
        out_env = (compute_cue_envelope(gl_c, sh_c, kernel_size=env_kernel).squeeze(1) == 0.0)
        res["outside_env_max_drift"] = float(
            torch.abs(torch.log(dp) - torch.log(d_froz_corr.float().clamp(min=1e-3)))[out_env].max()
        ) if out_env.any() else 0.0
    return res
