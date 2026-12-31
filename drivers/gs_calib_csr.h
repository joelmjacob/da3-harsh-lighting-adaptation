/**
 * @file    gs_calib_csr.h
 * @brief   Standalone bare-metal C register map & helper API for the
 *          glare_shadow_conf_calib_hw AXI4-Lite streaming IP core.
 *
 * Matches hw_golden/config.json and rtl/pkg/gs_calib_pkg.sv exactly.
 * Pure C99 / MISRA-friendly, zero OS or vendor SDK dependencies.
 */

#ifndef GS_CALIB_CSR_H
#define GS_CALIB_CSR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CSR byte offsets */
#define GS_CSR_CTRL          0x00u
#define GS_CSR_STATUS        0x04u
#define GS_CSR_FRAME_DIM     0x08u
#define GS_CSR_CUE_THRESH    0x0Cu
#define GS_CSR_ANALYTIC_GAIN 0x10u
#define GS_CSR_REF_LOG_D_EXT 0x14u
#define GS_CSR_REF_LOG_D_OBS 0x18u
#define GS_CSR_W_LOAD_ADDR   0x1Cu
#define GS_CSR_W_LOAD_DATA   0x20u

/* CTRL bits */
#define GS_CTRL_EN           (1u << 0)
#define GS_CTRL_MODE_SHIFT   1u
#define GS_CTRL_MODE_MASK    (3u << GS_CTRL_MODE_SHIFT)
#define GS_CTRL_USE_EXT_REF  (1u << 3)
#define GS_CTRL_SOFT_RESET   (1u << 4)

/* STATUS bits */
#define GS_STAT_BUSY         (1u << 0)
#define GS_STAT_FRAME_DONE   (1u << 1) /* W1C */
#define GS_STAT_OVERFLOW     (1u << 2) /* sticky until soft_reset */
#define GS_STAT_REF_VALID    (1u << 3)

/* Operating modes */
typedef enum {
    GS_MODE_BYPASS_FLAGS = 0u,
    GS_MODE_ANALYTIC     = 1u,
    GS_MODE_CNN          = 2u
} gs_mode_t;

/* Default parameter counts (Track A-2 conf_only) */
#define GS_TOTAL_WEIGHTS_I8  2728u
#define GS_TOTAL_BIASES_I32  161u
#define GS_TOTAL_PARAMS      (GS_TOTAL_WEIGHTS_I8 + GS_TOTAL_BIASES_I32)

/* Hazard flag bitmasks (output beat bits [35:32]) */
#define GS_FLAG_GLARE        (1u << 0)
#define GS_FLAG_SHADOW       (1u << 1)
#define GS_FLAG_EDGE         (1u << 2)
#define GS_FLAG_CLAMP        (1u << 3)

static inline void gs_write32(uintptr_t base, uint32_t offset, uint32_t value) {
    *(volatile uint32_t *)(base + offset) = value;
}

static inline uint32_t gs_read32(uintptr_t base, uint32_t offset) {
    return *(volatile uint32_t *)(base + offset);
}

static inline void gs_soft_reset(uintptr_t base) {
    gs_write32(base, GS_CSR_CTRL, GS_CTRL_SOFT_RESET);
}

static inline void gs_set_frame_dim(uintptr_t base, uint16_t width, uint16_t height) {
    gs_write32(base, GS_CSR_FRAME_DIM, ((uint32_t)height << 16) | (uint32_t)width);
}

static inline void gs_set_cue_thresh(uintptr_t base, uint8_t glare_u8, uint8_t shadow_u8, uint8_t edge_u8) {
    gs_write32(base, GS_CSR_CUE_THRESH,
               ((uint32_t)edge_u8 << 16) | ((uint32_t)shadow_u8 << 8) | (uint32_t)glare_u8);
}

static inline void gs_set_analytic_gains(uintptr_t base, uint16_t b_sh_q8, uint16_t b_gl_q8, uint16_t min_mult_q8) {
    uint32_t v = (((uint32_t)min_mult_q8 & 0x1FFu) << 18) |
                 (((uint32_t)b_gl_q8     & 0x1FFu) << 9)  |
                 ((uint32_t)b_sh_q8      & 0x1FFu);
    gs_write32(base, GS_CSR_ANALYTIC_GAIN, v);
}

static inline void gs_configure(uintptr_t base, gs_mode_t mode, uint16_t width, uint16_t height,
                                uint8_t use_ext_ref, int16_t ref_ext_q8) {
    gs_soft_reset(base);
    gs_set_frame_dim(base, width, height);
    gs_write32(base, GS_CSR_REF_LOG_D_EXT, (uint32_t)(uint16_t)ref_ext_q8);
    uint32_t ctrl = GS_CTRL_EN | (((uint32_t)mode << GS_CTRL_MODE_SHIFT) & GS_CTRL_MODE_MASK)
                  | (use_ext_ref ? GS_CTRL_USE_EXT_REF : 0u);
    gs_write32(base, GS_CSR_CTRL, ctrl);
}

static inline int16_t gs_get_ref_log_d_obs(uintptr_t base) {
    return (int16_t)(gs_read32(base, GS_CSR_REF_LOG_D_OBS) & 0xFFFFu);
}

static inline uint32_t gs_get_status(uintptr_t base) {
    return gs_read32(base, GS_CSR_STATUS);
}

static inline void gs_clear_frame_done(uintptr_t base) {
    gs_write32(base, GS_CSR_STATUS, GS_STAT_FRAME_DONE);
}

/**
 * @brief Hot-load flattened weights (INT8 in LSB byte, addr 0..2727) followed by
 *        biases (INT32, addr 2728..2888) without FPGA re-synthesis.
 */
static inline void gs_load_params(uintptr_t base, const int8_t *weights, uint32_t n_w,
                                  const int32_t *biases, uint32_t n_b) {
    gs_write32(base, GS_CSR_W_LOAD_ADDR, 0u);
    for (uint32_t i = 0u; i < n_w; ++i) {
        gs_write32(base, GS_CSR_W_LOAD_DATA, (uint32_t)(uint8_t)weights[i]);
    }
    for (uint32_t i = 0u; i < n_b; ++i) {
        gs_write32(base, GS_CSR_W_LOAD_DATA, (uint32_t)biases[i]);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* GS_CALIB_CSR_H */
