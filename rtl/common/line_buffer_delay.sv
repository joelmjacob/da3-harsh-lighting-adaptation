// ============================================================================
// File        : line_buffer_delay.sv
// Description : Parameterized single-row BRAM-inferable shift buffer of length
//               up to W_MAX (runtime configurable width). Supports read-before-
//               write streaming update so 1 element shifts per active pulse.
// ============================================================================

module line_buffer_delay #(
    parameter int DATA_W = 8,
    parameter int W_MAX  = 504
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     s_clear,
    input  logic                     en,
    input  logic [$clog2(W_MAX)-1:0] col_addr,
    input  logic [DATA_W-1:0]        wr_data,
    output logic [DATA_W-1:0]        rd_data
);

    logic [DATA_W-1:0] ram [0:W_MAX-1];

    // Synchronous read-old-before-write (infers Intel M10K/M20K & Xilinx BRAM)
    always_ff @(posedge clk) begin
        if (en) begin
            rd_data       <= ram[col_addr];
            ram[col_addr] <= wr_data;
        end
    end

    // Note: rst_n & s_clear intentionally unused on RAM array to preserve
    // pure BRAM inference (consumers gate rd_data valid on row counter >= 1).
    logic _unused_ok;
    assign _unused_ok = &{1'b0, rst_n, s_clear};

endmodule
