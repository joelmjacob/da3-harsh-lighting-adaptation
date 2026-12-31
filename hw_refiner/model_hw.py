"""Track A-2: GlareShadowRefinerHW — FPGA-native streaming IP core model.

Design substitutions vs. v1 GlareShadowRefiner:
  1. GroupNorm(8, 32) x 6        -> Foldable BatchNorm2d (0 barriers, 0 runtime norm ops)
  2. GELU (27.1M/frame)          -> ReLU6 / Hardtanh(0, 6) (1 comparator+clamp, bounded h in [0, 6])
  3. Dense 3x3 C=32 d={1..12}    -> 2x multi-scale DW 3x3 + PW 1x1 C=8/16 d={1,2,4,6} (~57x57 RF)
  4. Exact median() sort barrier -> 64-bin power-of-2 log-depth histogram median (exact toggle available)
  5. Un-gated residual + b=-2.0  -> Restored Step-3d cue_env max-pool gate (0.00% clean-midtone drift)
"""

from __future__ import annotations

import copy
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cues import compute_cue_envelope, compute_illumination_cues, log_depth_hist_median


def _relu6() -> nn.Module:
    # Hardtanh(0, 6) matches ReLU6 exactly and avoids inplace quirks in hooks/export
    return nn.ReLU6(inplace=False)


def _fold_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Mathematically fold BatchNorm2d into preceding Conv2d (works for standard & depthwise)."""
    folded = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        folded.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
        b_orig = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        folded.bias.copy_((b_orig - bn.running_mean) * scale + bn.bias)
    return folded


class ConvBNReLU6(nn.Module):
    """Conv2d (bias=False) -> BatchNorm2d -> ReLU6, foldable to Conv2d(bias=True) -> ReLU6."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        padding_mode: str = "zeros",
        bn_momentum: float = 0.05,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
            padding_mode=padding_mode,
        )
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-5, momentum=bn_momentum)
        self.act = _relu6() if act else nn.Identity()
        self.is_folded = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_folded:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))

    def fold_bn_(self) -> None:
        if self.is_folded:
            return
        assert not self.training, "Call .eval() before folding BatchNorm."
        self.conv = _fold_conv_bn_pair(self.conv, self.bn)
        self.bn = nn.Identity()
        self.is_folded = True


class DWSepResBlockHW(nn.Module):
    """Depthwise 3x3 (dilated, replicate) + Pointwise 1x1 with bounded ReLU6 residual.

    Placing ReLU6 after the residual add strictly bounds every block's output
    in [0, 6], eliminating the unbounded positive residual drift seen in v1.
    """

    def __init__(self, ch: int, dilation: int, bn_momentum: float = 0.05) -> None:
        super().__init__()
        self.dw = ConvBNReLU6(
            ch, ch, kernel_size=3, padding=dilation, dilation=dilation,
            groups=ch, padding_mode="replicate", bn_momentum=bn_momentum, act=True,
        )
        self.pw = ConvBNReLU6(
            ch, ch, kernel_size=1, padding=0, dilation=1,
            groups=1, padding_mode="zeros", bn_momentum=bn_momentum, act=False,
        )
        self.out_act = _relu6()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(self.dw(x))
        return self.out_act(x + y)

    def fold_bn_(self) -> None:
        self.dw.fold_bn_()
        self.pw.fold_bn_()


class GlareShadowRefinerHW(nn.Module):
    """Track A-2 streaming illumination-aware depth & confidence calibration IP."""

    def __init__(
        self,
        c_hi: int = 8,
        c_lo: int = 16,
        dilations: Sequence[int] = (1, 2, 4, 6),
        env_kernel: int = 9,
        depth_scale: float = 0.75,
        conf_clamp: Tuple[float, float] = (-2.5, 1.0),
        enable_depth_head: bool = True,
        use_hist_median: bool = True,
        use_mean_ref: bool = False,
        hist_bins: int = 128,
        bn_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.c_hi = int(c_hi)
        self.c_lo = int(c_lo)
        self.dilations = tuple(int(d) for d in dilations)
        self.env_kernel = int(env_kernel)
        self.depth_scale = float(depth_scale)
        self.conf_clamp = (float(conf_clamp[0]), float(conf_clamp[1]))
        self.enable_depth_head = bool(enable_depth_head)
        self.use_hist_median = bool(use_hist_median)
        self.use_mean_ref = bool(use_mean_ref)
        self.hist_bins = int(hist_bins)

        self.stem = ConvBNReLU6(
            6, c_hi, kernel_size=3, padding=1, dilation=1,
            padding_mode="replicate", bn_momentum=bn_momentum, act=True,
        )
        self.down = ConvBNReLU6(
            c_hi, c_lo, kernel_size=2, stride=2, padding=0,
            padding_mode="zeros", bn_momentum=bn_momentum, act=True,
        )
        self.ctx_blocks = nn.ModuleList(
            [DWSepResBlockHW(c_lo, d, bn_momentum=bn_momentum) for d in self.dilations]
        )
        # Fuse delayed full-res 6-ch inputs/cues with upsampled context features
        self.fuse = ConvBNReLU6(
            6 + c_lo, c_hi, kernel_size=1, padding=0, bn_momentum=bn_momentum, act=True,
        )

        self.depth_head = nn.Conv2d(c_hi, 1, kernel_size=1, bias=True) if enable_depth_head else None
        self.conf_head = nn.Conv2d(c_hi, 1, kernel_size=1, bias=True)

        # Small non-zero init prevents the v1 vanishing-gradient trap while starting near identity
        if self.depth_head is not None:
            nn.init.normal_(self.depth_head.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.depth_head.bias)
        nn.init.normal_(self.conf_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.conf_head.bias)

    def forward(
        self,
        raw_depth: torch.Tensor,
        raw_conf: torch.Tensor,
        rgb_01: torch.Tensor,
        ref_log_d: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ):
        eps = 1e-3
        S, H, W = raw_depth.shape
        log_d = torch.log(raw_depth.clamp(min=eps)).unsqueeze(1)

        if ref_log_d is None:
            if self.use_mean_ref:
                # Streaming-native smooth mean log-depth (1 accumulator + 1 reciprocal multiply, zero bin-step jumps!)
                ref_val = log_d.flatten(1).mean(dim=1).view(S, 1, 1, 1)
            elif self.use_hist_median:
                ref_val = log_depth_hist_median(log_d, n_bins=self.hist_bins)
            else:
                ref_val = log_d.flatten(1).median(dim=1).values.view(S, 1, 1, 1)
        else:
            ref_val = ref_log_d.view(S, 1, 1, 1).to(device=log_d.device, dtype=log_d.dtype)

        log_d_rel = (log_d - ref_val).clamp(-5.0, 5.0)
        conf_feat = torch.log1p(raw_conf.clamp(min=0.0)).unsqueeze(1)
        Y, glare, shadow, grad = compute_illumination_cues(rgb_01)
        cue_env = compute_cue_envelope(glare, shadow, kernel_size=self.env_kernel)

        x6 = torch.cat([log_d_rel, conf_feat, Y, glare, shadow, grad], dim=1)
        s_feat = self.stem(x6)

        # Pad odd H/W by 1 pixel (replicate) before stride-2 downsample, crop back after upsample
        pad_h = H & 1
        pad_w = W & 1
        if pad_h or pad_w:
            s_in = F.pad(s_feat, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            s_in = s_feat
        H_pad, W_pad = s_in.shape[-2:]

        h_lo = self.down(s_in)
        down_out = h_lo
        ctx_outs = []
        for blk in self.ctx_blocks:
            h_lo = blk(h_lo)
            if return_intermediates:
                ctx_outs.append(h_lo)

        h_up = F.interpolate(h_lo, size=(H_pad, W_pad), mode="bilinear", align_corners=False)
        if pad_h or pad_w:
            h_up = h_up[:, :, :H, :W]

        f = self.fuse(torch.cat([x6, h_up], dim=1))

        if self.depth_head is not None:
            d_logit = self.depth_head(f)
            delta_log_d = self.depth_scale * torch.tanh(d_logit) * cue_env
            d_ref = torch.exp((log_d + delta_log_d).clamp(-10.0, 10.0)).squeeze(1)
        else:
            d_logit = torch.zeros_like(log_d)
            delta_log_d = torch.zeros_like(log_d)
            d_ref = raw_depth.clamp(min=eps)

        c_logit = self.conf_head(f).clamp(self.conf_clamp[0], self.conf_clamp[1])
        conf_ref = (raw_conf.unsqueeze(1).clamp(min=eps) * torch.exp(c_logit)).squeeze(1)

        if return_intermediates:
            inter = {
                "ref_log_d": ref_val,
                "x6": x6,
                "cue_env": cue_env,
                "stem": s_feat,
                "down": down_out,
                "ctx_outs": ctx_outs,
                "up": h_up,
                "fuse": f,
                "d_logit": d_logit,
                "c_logit": c_logit,
                "delta_log_d": delta_log_d,
                "d_ref": d_ref,
                "conf_ref": conf_ref,
            }
            return d_ref, conf_ref, delta_log_d.squeeze(1), cue_env.squeeze(1), inter
        return d_ref, conf_ref, delta_log_d.squeeze(1), cue_env.squeeze(1)

    def fold_bn(self) -> "GlareShadowRefinerHW":
        """Return an eval-mode deep copy with every BatchNorm2d folded into Conv2d."""
        m = copy.deepcopy(self).eval()
        m.stem.fold_bn_()
        m.down.fold_bn_()
        for blk in m.ctx_blocks:
            blk.fold_bn_()
        m.fuse.fold_bn_()
        return m


def estimate_hw_budget(model: GlareShadowRefinerHW, H: int = 280, W: int = 504) -> Dict[str, float]:
    """Compute exact folded inference params, MACs, INT8/INT16 line-buffer KB, and logical BRAM36k."""
    c_hi, c_lo, dils = model.c_hi, model.c_lo, model.dilations
    px = H * W
    H_pad, W_pad = H + (H & 1), W + (W & 1)
    px2 = (H_pad // 2) * (W_pad // 2)
    W2 = W_pad // 2

    p_stem = 6 * c_hi * 9 + c_hi
    p_down = c_hi * c_lo * 4 + c_lo
    p_ctx = len(dils) * ((c_lo * 9 + c_lo) + (c_lo * c_lo + c_lo))
    p_fuse = (6 + c_lo) * c_hi + c_hi
    p_heads = (c_hi + 1) * (2 if model.enable_depth_head else 1)
    params_folded = p_stem + p_down + p_ctx + p_fuse + p_heads

    macs = (
        px * (6 * c_hi * 9)
        + px2 * (c_hi * c_lo * 4 + len(dils) * (c_lo * 9 + c_lo * c_lo))
        + px * ((6 + c_lo) * c_hi + c_hi * (2 if model.enable_depth_head else 1))
    )

    ctx_rows_lo = sum(2 * d for d in dils)
    skip_rows_hi = 2 * sum(dils) + 2
    env_rows = max(0, model.env_kernel - 1) if model.enable_depth_head else 0
    lb_elems = W * 2 * 6 + W * env_rows + W_pad * c_hi + W2 * ctx_rows_lo * c_lo + W2 * c_lo + W * skip_rows_hi * 6
    rf_px = 1 + 2 + 2 * (2 * sum(dils) + 1)

    return {
        "H": H,
        "W": W,
        "params_folded": params_folded,
        "params_trainable": sum(p.numel() for p in model.parameters()),
        "macs_M": round(macs / 1e6, 2),
        "mac_units_30fps_200MHz": round((macs * 30.0) / 200e6, 1),
        "weights_KB_i8": round(params_folded / 1024.0, 2),
        "lb_KB_i8": round(lb_elems / 1024.0, 2),
        "lb_KB_i16": round(lb_elems * 2 / 1024.0, 2),
        "bram36k_logical_i8": round((params_folded + lb_elems) / 4608.0, 1),
        "bram36k_logical_i16": round((params_folded * 2 + lb_elems * 2) / 4608.0, 1),
        "rf_px": rf_px,
        "ddr_barriers": 0,
    }
