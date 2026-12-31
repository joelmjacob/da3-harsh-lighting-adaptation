# Standard vendor-agnostic synthesis / simulation filelist
# Usage (from repository root):
#   ModelSim / Questa : vlog -sv -lint -f rtl/filelist.f
#   Vivado / Quartus  : add files in listed order (package first)
#   Verilator         : verilator --lint-only -f rtl/filelist.f

rtl/pkg/gs_calib_pkg.sv
rtl/common/round_shift_sat.sv
rtl/common/stream_fifo.sv
rtl/common/line_buffer_delay.sv
rtl/frontend/ln_clz_lut.sv
rtl/frontend/cue_extract.sv
rtl/frontend/hist64_median.sv
rtl/frontend/analytic_mode1.sv
rtl/cnn/win3x3_dil_gen.sv
rtl/cnn/win2x2_s2_gen.sv
rtl/cnn/bilinear_2x_up.sv
rtl/cnn/cnn_weight_bank.sv
rtl/cnn/ctx_res_block_ii32.sv
rtl/cnn/cnn_engine_ii8.sv
rtl/ctrl/axi_lite_csr.sv
rtl/top/glare_shadow_conf_calib_top.sv
