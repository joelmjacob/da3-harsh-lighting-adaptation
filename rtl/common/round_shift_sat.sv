// ============================================================================
// File        : round_shift_sat.sv
// Description : Exact signed round-half-up arithmetic right shift + saturate,
//               matching fixed_point.py::rshift_round_sat() bit-for-bit.
//               Supports optional output register for timing closure (Fmax).
// ============================================================================

module round_shift_sat #(
    parameter int IN_W   = 24,
    parameter int OUT_W  = 12,
    parameter int SHIFT  = 6,
    parameter int REG_EN = 0
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     en,
    input  logic signed [IN_W-1:0]   in_data,
    input  logic signed [OUT_W-1:0]  sat_lo,
    input  logic signed [OUT_W-1:0]  sat_hi,
    output logic signed [OUT_W-1:0]  out_data,
    output logic                     overflow_flag
);

    logic signed [IN_W:0]   x_ext;
    logic signed [IN_W:0]   half_v;
    logic signed [IN_W:0]   shifted;
    logic signed [OUT_W-1:0] res_c;
    logic                    ovf_c;

    always_comb begin
        x_ext = {in_data[IN_W-1], in_data};
        if (SHIFT > 0) begin
            half_v  = (IN_W+1)'(1) <<< (SHIFT - 1);
            shifted = (x_ext + half_v) >>> SHIFT;
        end else if (SHIFT < 0) begin
            shifted = x_ext <<< (-SHIFT);
        end else begin
            shifted = x_ext;
        end

        if (shifted < $signed({{(IN_W+1-OUT_W){sat_lo[OUT_W-1]}}, sat_lo})) begin
            res_c = sat_lo;
            ovf_c = 1'b1;
        end else if (shifted > $signed({{(IN_W+1-OUT_W){sat_hi[OUT_W-1]}}, sat_hi})) begin
            res_c = sat_hi;
            ovf_c = 1'b1;
        end else begin
            res_c = shifted[OUT_W-1:0];
            ovf_c = 1'b0;
        end
    end

    generate
        if (REG_EN != 0) begin : gen_reg
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    out_data      <= '0;
                    overflow_flag <= 1'b0;
                end else if (en) begin
                    out_data      <= res_c;
                    overflow_flag <= ovf_c;
                end
            end
        end else begin : gen_comb
            assign out_data      = res_c;
            assign overflow_flag = ovf_c;
        end
    endgenerate

endmodule
