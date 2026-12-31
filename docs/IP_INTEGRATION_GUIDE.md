# `glare_shadow_conf_calib_hw` — IP Core Integration Guide & Datasheet

**Version:** `1.0.0-sim` (Hardened Simulation-Verified Release)
**Standard:** Synthesizable IEEE 1800-2012 SystemVerilog (vendor-agnostic; `0` errors / `0` warnings under ModelSim 2020.1 `vlog -sv -lint`)
**Golden Reference:** `hw_golden/` (`W8A12_Q4.8`, checkpoint `trackA2_hw_conf_only_folded.pt`, SHA-256 `90CD33763539443A712F0E6B0D085BBF36DCB0EB453F3D2EEBDE6FD091C736A1`)

---

## 1. Block Diagram

```mermaid
flowchart LR
    S_AXIS["AXI4-Stream Slave (56b): R,G,B,d_q,c_q"] --> CUE["cue_extract (BT.709 + sqrt_lut + 4b flags)"]
    CUE --> HIST["hist64_median (64-bin pow2, 0.32 us scan)"]
    CUE --> M0["Mode 0: Bypass + Flags (II=1)"]
    CUE --> M1["Mode 1: analytic_mode1 (II=1, CSR gains)"]
    CUE --> LN["ln_clz_lut (CLZ + 129-entry ROM, CE-gated)"]
    LN --> CNN["Mode 2: cnn_engine_ii8 (W8A12_Q4.8, II=8)"]
    HIST --> CNN
    WB["cnn_weight_bank (2,889 params, $readmemh + CSR)"] --> CNN
    M0 --> MUX["Mode Output Mux"]
    M1 --> MUX
    CNN --> MUX
    MUX --> M_AXIS["AXI4-Stream Master (36b): flags,d_out,c_out"]
    AXIL["AXI4-Lite Slave (0x00..0x20)"] --> CSR["axi_lite_csr"]
    CSR --> CUE
    CSR --> M1
    CSR --> WB
    CSR --> CNN
```

---

## 2. Port Summary (`glare_shadow_conf_calib_top`)

| Port Group | Signal | Width / Dir | Description |
| --- | --- | :---: | --- |
| Clock / Reset | `clk`, `rst_n` | `1b` in | Single clock domain (`200 MHz` ref), async active-low reset |
| AXI4-Lite Slave | `s_axil_{awaddr,wdata,wstrb,araddr,rdata,...}` | `8b/32b` | Full `OKAY` responses, byte strobes (`wstrb`), `BVALID`/`RVALID` hold |
| AXI4-Stream Slave | `s_axis_tdata` | `56b` in | `{R[7:0], G[7:0], B[7:0], d_q[15:0], c_q[15:0]}` |
| | `s_axis_{tvalid,tready,tlast,tuser}` | `1b` | Standard handshake; `tlast=EOL`, `tuser=SOF` |
| AXI4-Stream Master | `m_axis_tdata` | `36b` out | `{flags[3:0], d_out[15:0], c_out[15:0]}` (`d_out=0` if `INCLUDE_DEPTH_FIFO=0`) |
| | `m_axis_{tvalid,tready,tlast,tuser}` | `1b` | Exact self-aligned output framing; `flags={clamp,edge,shadow,glare}` |

---

## 3. Configuration Parameters & Verified Area/Throughput Pareto (`H_MAX = W_MAX = 504`)

| Config | `EXTRA_BANKS` | `INCLUDE_DEPTH_FIFO` | `SKIP_ROWS_CAP` | On-Chip RAM (`KB`) | Logical BRAM36k | `INT8×INT12` Mults | `64×64` Mode 2 `lat / tot` | Peak `skip_fifo` (`64×64`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default (High-Throughput)** | `1` | `1` | `42` | `559.47 KB` | `124.3` | `161` | **`27,382 / 68,133`** | `40.00 rows` |
| **Compact (BRAM-Saver)** | `0` | `0` | `40` | `472.85 KB` | `105.1` (`-15.5%`) | `161` | `32,794 / 90,293` | `37.56 rows` |

Full-frame Mode 2 verification (`@ 200 MHz`, **final `v1.0.0-sim` RTL** incl. 2-stage pipelined `stem` + `fuse` MAC→RQ):
- **`504×266` (`eth3d_v0`):** `1.094 ms` latency (`218,782 cyc`), `8.81 ms` frame time (`1,762,107 cyc`, `113.5 fps`), `0-LSB EXACT`, `0` protocol errors
- **`504×280` (`corner_v0`):** `1.094 ms` latency (`218,782 cyc`), `9.23 ms` frame time (`1,846,485 cyc`, `108.3 fps`), `0-LSB EXACT`, `0` protocol errors
- **`504×504` (`lunar_pit`):** `1.094 ms` latency (`218,782 cyc`), `15.98 ms` frame time (`3,196,533 cyc`, `62.6 fps`), `0-LSB EXACT`, `0` protocol errors
- **Modes 0 & 1 (`W=504`):** `2.54 µs` latency (`508 cyc`), **`II = 1.00 cyc/px` (`200 Mpx/s`)**, `0-LSB EXACT`, `0` protocol errors

---

## 4. AXI4-Lite CSR Map (`0x00..0x20`)

| Offset | Name | Access | Reset | Bit Fields |
| :---: | --- | :---: | :---: | --- |
| `0x00` | `CTRL` | R/W | `0x05` | `[0]=en`, `[2:1]=mode (0/1/2)`, `[3]=use_ext_ref_log_d`, `[4]=soft_reset (self-clearing)` |
| `0x04` | `STATUS` | R / W1C | `0x00` | `[0]=busy`, `[1]=frame_done (W1C)`, `[2]=overflow_sticky`, `[3]=ref_valid` |
| `0x08` | `FRAME_DIM` | R/W | `0x0118_01F8` | `[15:0]=width (<=W_MAX)`, `[31:16]=height (<=H_MAX)` (`504×280` default) |
| `0x0C` | `CUE_THRESH` | R/W | `0x0040_2ED1` | `[7:0]=glare(209)`, `[15:8]=shadow(46)`, `[23:16]=edge(64)` |
| `0x10` | `ANALYTIC_GAIN` | R/W | `0x0100_E68D` | `[8:0]=b_sh_q8(141)`, `[17:9]=b_gl_q8(115)`, `[26:18]=min_mult_q8(64)` |
| `0x14` | `REF_LOG_D_EXT` | R/W | `0x0000` | `[15:0]=signed Q4.8` external seed / still-image `ref_log_d` |
| `0x18` | `REF_LOG_D_OBS` | RO | `0x0000` | `[15:0]=signed Q4.8` last frame `hist64` median |
| `0x1C` | `W_LOAD_ADDR` | R/W | `0x000` | Flat word address `0..2888` (auto-increments on `0x20` write) |
| `0x20` | `W_LOAD_DATA` | WO | — | `0..2727`: `INT8` weight (LSB byte); `2728..2888`: `INT32` bias |

### `hist64` Streaming vs. Single Still-Frame Contract
- **Video Streaming (`use_ext_ref_log_d = 0`):** Frame `0` uses `REF_LOG_D_EXT`; frames `1..N` automatically use frame `t-1`'s `hist64` median (`0` DDR barriers). Verified bit-exact in `Mode2_Video_Frm1_AutoRef`.
- **Single Still Image (`use_ext_ref_log_d = 1`):** Pass 1 streams the frame to compute `REF_LOG_D_OBS` (`+64` cycles); host copies `REF_LOG_D_OBS → REF_LOG_D_EXT` and runs Pass 2 for exact single-frame parity.

---

## 5. Verification Coverage Matrix (ModelSim 2020.1, `vlog -sv -lint`)

| Check | Status |
| --- | :---: |
| Strict SV lint (`vlog -sv -lint`) across 16 RTL + 3 TB files | **`0` errors, `0` warnings** |
| All 8 unit suites (`round_shift_sat` `REG_EN=0 & 1`, `ln_clz_lut`, `hist64`, `bilinear_2x_up`, `line_buffer_delay`, `stream_fifo`, `win3x3_dil_gen DIL=2 EXTRA_BANKS=0`) | **PASS (`0` err)** |
| Continuous AXI4-Stream & AXI4-Lite stability/X-Z monitor (`axi_protocol_checker.sv`, incl. `!bready` & `!rready` stalls) | **`0` protocol errors** |
| AXI4-Lite CSR contract (`reset`, `wstrb`, `RO`, `unmapped`, `en=0`, `STATUS W1C`, `CUE_THRESH`, `ANALYTIC_GAIN`) | **PASS** |
| `STATUS[2]` (`overflow_sticky`) positive fault injection + `soft_reset` clear | **PASS** |
| Modes 0/1/2 `64×64` bit-exact golden match (Default & Compact configs) | **`0-LSB EXACT`** |
| Bursty backpressure stress (1–12 cyc random valid/ready stalls) | **`0-LSB EXACT` (`0%` stall loss)** |
| Odd-dimension replicate padding & upsample crop (`21×19`) | **`0-LSB EXACT`** |
| Multi-frame video auto `hist64` handoff (`use_ext_ref_log_d=0`) | **`0-LSB EXACT`** |
| Mid-frame `soft_reset` abort & full recovery | **`0-LSB EXACT`** |
| Full `2,889`-parameter runtime CSR reload (`0..2888`) + `Odd_21x19` re-verify | **`0-LSB EXACT`** |
| Full-frame regression on final `v1.0.0-sim` RTL (`504×266`, `504×504`, `504×280`) — **`1,654,724` total checked px** | **`0-LSB EXACT`** |

---

## 6. Deliverables Map & Future Target-FPGA Checklist

- **RTL & Filelist:** [rtl/filelist.f](../rtl/filelist.f) (`16` synthesizable `.sv` files)
- **Simulation & Make:** [sim/run_modelsim.ps1](../sim/run_modelsim.ps1), [sim/Makefile](../sim/Makefile), [sim/axi_protocol_checker.sv](../sim/axi_protocol_checker.sv)
- **Timing Template:** [constraints/glare_shadow_conf_calib_top.sdc](../constraints/glare_shadow_conf_calib_top.sdc)
- **Host Drivers:** [drivers/gs_calib_csr.h](../drivers/gs_calib_csr.h) (bare-metal C99), [drivers/gs_calib_driver.py](../drivers/gs_calib_driver.py) (Python/PYNQ/cosim)
- **When you pick a real FPGA later:**
  1. Import `rtl/filelist.f` + `hw_golden/{weights_mem,luts_mem}/*.mem` into Quartus / Vivado.
  2. Adapt `constraints/glare_shadow_conf_calib_top.sdc` to the board clock/PLL and run synthesis + P&R STA (`Fmax`, exact M10K/M20K/BRAM36K, DSP, power).
  3. Wrap in Platform Designer (`_hw.tcl`) or Vivado IP-XACT (`component.xml`) with AXI DMA and validate with `drivers/gs_calib_csr.h` or `drivers/gs_calib_driver.py`.
