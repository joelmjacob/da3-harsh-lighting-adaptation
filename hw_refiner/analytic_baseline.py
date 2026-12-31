"""Option 4: Zero-ML analytical illumination-cue confidence & mask baseline.

Hardware-trivial baseline (0 learned weights, ~4.4 KB LB, ~5 ops/px) used to
verify that learned GlareShadowRefinerHW genuinely adds value beyond a static
pixel-threshold attenuation rule.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cues import compute_cue_envelope, compute_illumination_cues


class AnalyticCueCalibrator(nn.Module):
    """Non-learned confidence attenuation & diagnostic bitmask generator.

    Formula (hardware-native, multiplier-light):
      mult = (1 - b_sh * shadow) * (1 - b_gl * glare) * (1 - b_gr * grad)
      conf_ref = clamp(raw_conf, min=1e-3) * clamp(mult, min=min_mult, max=1.0)
      depth_ref = raw_depth (exact 0.00% drift)
    """

    def __init__(
        self,
        b_sh: float = 0.55,
        b_gl: float = 0.45,
        b_gr: float = 0.0,
        min_mult: float = 0.25,
        env_kernel: int = 9,
    ) -> None:
        super().__init__()
        self.b_sh = float(b_sh)
        self.b_gl = float(b_gl)
        self.b_gr = float(b_gr)
        self.min_mult = float(min_mult)
        self.env_kernel = int(env_kernel)

    @torch.no_grad()
    def forward(
        self,
        raw_depth: torch.Tensor,
        raw_conf: torch.Tensor,
        rgb_01: torch.Tensor,
    ):
        Y, glare, shadow, grad = compute_illumination_cues(rgb_01)
        cue_env = compute_cue_envelope(glare, shadow, kernel_size=self.env_kernel)
        mult = (
            (1.0 - self.b_sh * shadow)
            * (1.0 - self.b_gl * glare)
            * (1.0 - self.b_gr * grad)
        ).clamp(min=self.min_mult, max=1.0)
        d_ref = raw_depth.clamp(min=1e-3)
        c_ref = (raw_conf.unsqueeze(1).clamp(min=1e-3) * mult).squeeze(1)
        delta_log_d = torch.zeros_like(d_ref)
        return d_ref, c_ref, delta_log_d, cue_env.squeeze(1)
