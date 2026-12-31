# `glare_shadow_conf_calib_hw` — Reproducible Streaming FPGA IP Core (`v1.0.0-sim`)

Vendor-agnostic, synthesizable **IEEE 1800-2012 SystemVerilog** IP core implementing the frozen Phase 3 `W8A12_Q4.8` golden model for Depth Anything 3 harsh-lighting confidence calibration (`0` DDR frame barriers, exact depth wire pass-through).

- **Lint clean:** **`0` errors, `0` warnings** under ModelSim 2020.1 `vlog -sv -lint`
- **Bit-exact verified:** **`0-LSB EXACT`** across **`1,654,724` pixel checks** on final `v1.0.0-sim` RTL — 8 unit suites (incl. `REG_EN=1`), Modes 0/1/2, bursty backpressure, odd `21×19`, multi-frame video auto `hist64`, mid-frame `soft_reset`, CSR contract sweep (`wstrb`, `RO`, `W1C`, `CUE_THRESH`, `ANALYTIC_GAIN`, `!rready`/`!bready`), `overflow_sticky` fault injection, full `2,889`-param CSR reload, compact BRAM config, and full-frame `504×266`, `504×504`, `504×280`
- **Protocol clean:** **`0` errors** on continuous AXI4-Stream / AXI4-Lite stability & X/Z monitor (`sim/axi_protocol_checker.sv`)

See **[docs/IP_INTEGRATION_GUIDE.md](../docs/IP_INTEGRATION_GUIDE.md)** for the full datasheet, block diagram, CSR register map, area-vs-throughput Pareto table, and target-FPGA integration checklist.

## Package Layout

- `rtl/filelist.f` — standard EDA synthesis/simulation filelist (package first)
- `rtl/pkg/gs_calib_pkg.sv` — widths, Q-formats, CSR map, per-layer shifts, `rshift_round_sat_fn`
- `rtl/common/` — `round_shift_sat.sv`, `stream_fifo.sv`, `line_buffer_delay.sv`
- `rtl/frontend/` — `ln_clz_lut.sv`, `cue_extract.sv`, `hist64_median.sv`, `analytic_mode1.sv`
- `rtl/cnn/` — `win3x3_dil_gen.sv`, `win2x2_s2_gen.sv`, `bilinear_2x_up.sv`, `cnn_weight_bank.sv`, `ctx_res_block_ii32.sv`, `cnn_engine_ii8.sv`
- `rtl/ctrl/axi_lite_csr.sv` — AXI4-Lite slave (`0x00..0x20`) + auto-increment weight/bias loader
- `rtl/top/glare_shadow_conf_calib_top.sv` — top-level 3-mode IP core
- `constraints/glare_shadow_conf_calib_top.sdc` — generic `200 MHz` SDC template
- `drivers/` — bare-metal C99 header (`gs_calib_csr.h`) + Python/PYNQ/cosim helper (`gs_calib_driver.py`)
- `sim/` — `run_modelsim.ps1`, `Makefile`, `axi_protocol_checker.sv`, `tb_unit_primitives.sv`, `tb_glare_shadow_top.sv`, `export_extra_vectors.py`
- `hw_golden/` — frozen `W8A12_Q4.8` weights, ROM LUTs, and verification vectors

## Quick Reproduce (ModelSim Intel FPGA Starter Edition 2020.1)

```powershell
# Default suite (~90s): lint + 7 unit tests + default config + compact BRAM config
powershell -ExecutionPolicy Bypass -File sim\run_modelsim.ps1

# Full-frame regression (~12m): adds 504x266, 504x504, and 504x280 corner cases
powershell -ExecutionPolicy Bypass -File sim\run_modelsim.ps1 -FullFrame
```

On Linux/MSYS with `make`: `cd sim && make` (or `make full_frame`).

## Top-Level Parameters

| Parameter | Default | Description |
| --- | :---: | --- |
| `H_MAX`, `W_MAX` | `504`, `504` | Max frame dimensions (`>= 2`) |
| `SKIP_ROWS_CAP` | `42` | Skip/sideband FIFO row capacity (measured invariant peak: `40.00` rows @ `EXTRA_BANKS=1`, `37.56` @ `EXTRA_BANKS=0`) |
| `EXTRA_BANKS` | `1` | `1`: bubble-free `2·DIL+2` row banks; `0`: tighter `2·DIL+1` BRAM |
| `INCLUDE_DEPTH_FIFO` | `1` | `1`: internal self-aligned `d_q`; `0`: saves `41.3 KB` (`d_out=0`, host aligns `d_q`) |
| `W_MEM_DIR`, `LUT_MEM_DIR` | `"../hw_golden/..."` | Paths to `$readmemh` weight/bias and LUT `.mem` directories |
