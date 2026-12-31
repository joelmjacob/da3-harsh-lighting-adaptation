"""Host-side Python driver & stream packing helper for glare_shadow_conf_calib_hw.

Works identically with PYNQ MMIO, Verilator/cocotb bridges, or custom UART/PCIe
AXI-Lite callbacks. Matches hw_golden/config.json and rtl/pkg/gs_calib_pkg.sv.
"""

from __future__ import annotations

import os
from typing import Callable, List, Tuple

import numpy as np

CSR_CTRL = 0x00
CSR_STATUS = 0x04
CSR_FRAME_DIM = 0x08
CSR_CUE_THRESH = 0x0C
CSR_ANALYTIC_GAIN = 0x10
CSR_REF_LOG_D_EXT = 0x14
CSR_REF_LOG_D_OBS = 0x18
CSR_W_LOAD_ADDR = 0x1C
CSR_W_LOAD_DATA = 0x20

MODE_BYPASS_FLAGS = 0
MODE_ANALYTIC = 1
MODE_CNN = 2

# Exact C-order load sequence matching cnn_weight_bank.sv flat address map (0..2888)
LAYER_MEM_ORDER: List[str] = [
    "stem_conv",
    "down_conv",
    "ctx_blocks_0_dw_conv", "ctx_blocks_0_pw_conv",
    "ctx_blocks_1_dw_conv", "ctx_blocks_1_pw_conv",
    "ctx_blocks_2_dw_conv", "ctx_blocks_2_pw_conv",
    "ctx_blocks_3_dw_conv", "ctx_blocks_3_pw_conv",
    "fuse_conv",
    "conf_head",
]


def pack_axis_input_beats(rgb_01: np.ndarray, raw_depth: np.ndarray, raw_conf: np.ndarray) -> np.ndarray:
    """Pack (3,H,W) RGB [0..1], (H,W) depth, (H,W) conf -> (H*W,) uint64 AXI-S 56b beats."""
    rgb_u8 = np.clip(np.round(rgb_01 * 255.0), 0, 255).astype(np.uint64)
    d_q = np.clip(np.round(np.maximum(raw_depth, 1e-3) * 512.0), 1, 65535).astype(np.uint64)
    c_q = np.clip(np.round(np.maximum(raw_conf, 0.0) * 1024.0), 0, 65535).astype(np.uint64)
    beats = (
        (rgb_u8[0] << 48)
        | (rgb_u8[1] << 40)
        | (rgb_u8[2] << 32)
        | (d_q << 16)
        | c_q
    )
    return beats.reshape(-1)


def unpack_axis_output_beats(beats_u64: np.ndarray, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack (H*W,) uint64 AXI-S 36b beats -> (flags_u4, depth_f, conf_f) of shape (H,W)."""
    flat = np.asarray(beats_u64, dtype=np.uint64).reshape(h, w)
    flags = ((flat >> 32) & 0xF).astype(np.uint8)
    depth_f = (((flat >> 16) & 0xFFFF).astype(np.float32)) / 512.0
    conf_f = ((flat & 0xFFFF).astype(np.float32)) / 1024.0
    return flags, depth_f, conf_f


class GSCalibDriver:
    """Thin AXI4-Lite driver accepting generic read32(offset)/write32(offset, val) callbacks."""

    def __init__(self, write32: Callable[[int, int], None], read32: Callable[[int], int]) -> None:
        self._wr = write32
        self._rd = read32

    def soft_reset(self) -> None:
        self._wr(CSR_CTRL, 0x10)

    def configure(self, mode: int, width: int, height: int,
                  use_ext_ref: bool = False, ref_ext_q8: int = 0) -> None:
        self.soft_reset()
        self._wr(CSR_FRAME_DIM, ((int(height) & 0xFFFF) << 16) | (int(width) & 0xFFFF))
        self._wr(CSR_REF_LOG_D_EXT, int(ref_ext_q8) & 0xFFFF)
        ctrl = 0x1 | ((int(mode) & 0x3) << 1) | ((1 if use_ext_ref else 0) << 3)
        self._wr(CSR_CTRL, ctrl)

    def set_cue_thresholds(self, glare_u8: int = 209, shadow_u8: int = 46, edge_u8: int = 64) -> None:
        self._wr(CSR_CUE_THRESH, ((edge_u8 & 0xFF) << 16) | ((shadow_u8 & 0xFF) << 8) | (glare_u8 & 0xFF))

    def set_analytic_gains(self, b_sh_q8: int = 141, b_gl_q8: int = 115, min_mult_q8: int = 64) -> None:
        val = ((min_mult_q8 & 0x1FF) << 18) | ((b_gl_q8 & 0x1FF) << 9) | (b_sh_q8 & 0x1FF)
        self._wr(CSR_ANALYTIC_GAIN, val)

    def read_status(self) -> dict:
        s = self._rd(CSR_STATUS)
        return {
            "raw": s,
            "busy": bool(s & 0x1),
            "frame_done": bool(s & 0x2),
            "overflow": bool(s & 0x4),
            "ref_valid": bool(s & 0x8),
        }

    def clear_frame_done(self) -> None:
        self._wr(CSR_STATUS, 0x2)

    def read_ref_log_d_obs_q8(self) -> int:
        v = self._rd(CSR_REF_LOG_D_OBS) & 0xFFFF
        return v - 0x10000 if (v & 0x8000) else v

    def load_weights_from_dir(self, weights_mem_dir: str) -> int:
        """Hot-load all 12 layers' .mem files (2,728 INT8 weights + 161 INT32 biases) via CSRs."""
        self._wr(CSR_W_LOAD_ADDR, 0)
        count = 0
        for suffix in ("_w.mem", "_b.mem"):
            for name in LAYER_MEM_ORDER:
                path = os.path.join(weights_mem_dir, f"{name}{suffix}")
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        s = line.strip()
                        if s:
                            self._wr(CSR_W_LOAD_DATA, int(s, 16) & 0xFFFFFFFF)
                            count += 1
        return count
