# =============================================================================
# File        : glare_shadow_conf_calib_top.sdc
# Description : Generic vendor-agnostic SDC timing constraint template (200 MHz).
#               Adapt pin/clock names & I/O delays to your target FPGA / board
#               when integrating in Intel Quartus Prime or AMD/Xilinx Vivado.
# =============================================================================

# Primary core clock: 200 MHz (5.000 ns period)
create_clock -name core_clk -period 5.000 [get_ports {clk}]

# Clock uncertainty (adjust after target PLL jitter characterization)
set_clock_uncertainty -setup 0.150 [get_clocks {core_clk}]
set_clock_uncertainty -hold  0.050 [get_clocks {core_clk}]

# Asynchronous active-low reset (assert async, deassert synchronized externally)
set_false_path -from [get_ports {rst_n}]

# Placeholder I/O delays (replace with actual upstream/downstream timing budgets)
# set_input_delay  -clock core_clk -max 1.200 [get_ports {s_axis_* s_axil_*}]
# set_input_delay  -clock core_clk -min 0.200 [get_ports {s_axis_* s_axil_*}]
# set_output_delay -clock core_clk -max 1.200 [get_ports {m_axis_* s_axil_*}]
# set_output_delay -clock core_clk -min 0.200 [get_ports {m_axis_* s_axil_*}]

# If integrating as a standalone hardened IP inside an SoC, let your top-level
# SDC constrain AXI4-Stream / AXI4-Lite boundaries instead of uncommenting above.
