"""Hardware-friendly illumination-aware depth & confidence refinement package (Track A-2)."""

from .cues import (
    compute_illumination_cues,
    compute_cue_envelope,
    compute_eval_masks,
    bt709_luma_u8_shift,
    log_depth_hist_median,
)
from .analytic_baseline import AnalyticCueCalibrator
from .model_hw import GlareShadowRefinerHW, estimate_hw_budget

__all__ = [
    "compute_illumination_cues",
    "compute_cue_envelope",
    "compute_eval_masks",
    "bt709_luma_u8_shift",
    "log_depth_hist_median",
    "AnalyticCueCalibrator",
    "GlareShadowRefinerHW",
    "estimate_hw_budget",
]
