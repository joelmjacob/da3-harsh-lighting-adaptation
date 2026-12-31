# Reproducible simulation Makefile for ModelSim / Questa / compatible SV tools
# Run from sim/:
#   make              # lint + unit + default + compact BRAM configs
#   make full_frame   # adds eth3d 504x266, lunar 504x504, corner 504x280
#   make clean

RTL_SRCS = \
	../rtl/pkg/gs_calib_pkg.sv \
	../rtl/common/round_shift_sat.sv \
	../rtl/common/stream_fifo.sv \
	../rtl/common/line_buffer_delay.sv \
	../rtl/frontend/ln_clz_lut.sv \
	../rtl/frontend/cue_extract.sv \
	../rtl/frontend/hist64_median.sv \
	../rtl/frontend/analytic_mode1.sv \
	../rtl/cnn/win3x3_dil_gen.sv \
	../rtl/cnn/win2x2_s2_gen.sv \
	../rtl/cnn/bilinear_2x_up.sv \
	../rtl/cnn/cnn_weight_bank.sv \
	../rtl/cnn/ctx_res_block_ii32.sv \
	../rtl/cnn/cnn_engine_ii8.sv \
	../rtl/ctrl/axi_lite_csr.sv \
	../rtl/top/glare_shadow_conf_calib_top.sv

TB_SRCS = axi_protocol_checker.sv tb_unit_primitives.sv tb_glare_shadow_top.sv

.PHONY: all compile unit sim_default sim_compact full_frame clean

all: compile unit sim_default sim_compact

compile:
	rm -rf work
	vlib work
	vlog -sv -lint +acc=rn $(RTL_SRCS) $(TB_SRCS)

unit: compile
	vsim -c -do "run -all; quit -f" work.tb_unit_primitives

sim_default: compile
	vsim -c -GODD_REF_EXT=336 -GEXTRA_BANKS_TB=1 -GINCLUDE_DEPTH_TB=1 -do "run -all; quit -f" work.tb_glare_shadow_top

sim_compact: compile
	vsim -c -GODD_REF_EXT=336 -GEXTRA_BANKS_TB=0 -GINCLUDE_DEPTH_TB=0 -do "run -all; quit -f" work.tb_glare_shadow_top

full_frame: compile
	vsim -c -GH_MAX_TB=266 -GW_MAX_TB=504 -GIMG_W_TB=504 -GIMG_H_TB=266 -GREF_EXT_TB=65520 -GRUN_EXT_TESTS=0 \
	  -GVEC_IN=../hw_golden/vectors/eth3d_v0_in.mem -GVEC_EXP0=../hw_golden/vectors/eth3d_v0_mode0_exp.mem \
	  -GVEC_EXP1=../hw_golden/vectors/eth3d_v0_mode1_exp.mem -GVEC_EXP2=../hw_golden/vectors/eth3d_v0_exp.mem \
	  -do "run -all; quit -f" work.tb_glare_shadow_top
	vsim -c -GH_MAX_TB=504 -GW_MAX_TB=504 -GIMG_W_TB=504 -GIMG_H_TB=504 -GREF_EXT_TB=65520 -GRUN_EXT_TESTS=0 \
	  -GVEC_IN=../hw_golden/vectors/lunar_pit_in.mem -GVEC_EXP0=../hw_golden/vectors/lunar_pit_mode0_exp.mem \
	  -GVEC_EXP1=../hw_golden/vectors/lunar_pit_mode1_exp.mem -GVEC_EXP2=../hw_golden/vectors/lunar_pit_exp.mem \
	  -do "run -all; quit -f" work.tb_glare_shadow_top
	vsim -c -GH_MAX_TB=280 -GW_MAX_TB=504 -GIMG_W_TB=504 -GIMG_H_TB=280 -GREF_EXT_TB=64784 -GRUN_EXT_TESTS=0 \
	  -GVEC_IN=../hw_golden/vectors/corner_v0_in.mem -GVEC_EXP0=../hw_golden/vectors/corner_v0_mode0_exp.mem \
	  -GVEC_EXP1=../hw_golden/vectors/corner_v0_mode1_exp.mem -GVEC_EXP2=../hw_golden/vectors/corner_v0_exp.mem \
	  -do "run -all; quit -f" work.tb_glare_shadow_top

clean:
	rm -rf work transcript vsim.wlf
