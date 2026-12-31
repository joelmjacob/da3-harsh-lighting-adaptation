// ============================================================================
// File        : analytic_mode1.sv
// Description : Zero-ML Option 4 analytic confidence calibrator (Mode 1).
//               Runs at II=1 (1 px/clk) with full ready/valid backpressure and
//               CSR-tunable b_sh_q8, b_gl_q8, min_mult_q8. Takes pre-computed
//               gl_q8, sh_q8, flags, d_q, c_q from cue_extract so hazard flags
//               (including edge!) match Mode 0 and Mode 2 bit-for-bit.
// ============================================================================

module analytic_mode1 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        s_clear,
    input  logic [8:0]  b_sh_q8,
    input  logic [8:0]  b_gl_q8,
    input  logic [8:0]  min_mult_q8,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic [8:0]  in_gl_q8,
    input  logic [8:0]  in_sh_q8,
    input  logic [15:0] in_d_q,
    input  logic [15:0] in_c_q,
    input  logic [3:0]  in_flags,
    input  logic        in_sof,
    input  logic        in_eol,
    output logic        out_valid,
    input  logic        out_ready,
    output logic [15:0] out_d_q,
    output logic [15:0] out_c_q,
    output logic [3:0]  out_flags,
    output logic        out_sof,
    output logic        out_eol
);

    logic pipe_en;
    assign pipe_en  = (!out_valid) || out_ready;
    assign in_ready = pipe_en;

    logic [8:0]  f_sh, f_gl, mult_q8;
    logic [17:0] sh_term, gl_term, prod_fg;
    logic [15:0] c_clamped;
    logic [25:0] c_mult;

    always_comb begin
        sh_term = (18'(b_sh_q8) * 18'(in_sh_q8) + 18'd128) >> 8;
        gl_term = (18'(b_gl_q8) * 18'(in_gl_q8) + 18'd128) >> 8;
        f_sh    = (sh_term >= 18'd256) ? 9'd0 : 9'(18'd256 - sh_term);
        f_gl    = (gl_term >= 18'd256) ? 9'd0 : 9'(18'd256 - gl_term);
        prod_fg = (18'(f_sh) * 18'(f_gl) + 18'd128) >> 8;
        if (prod_fg < 18'(min_mult_q8)) mult_q8 = min_mult_q8;
        else if (prod_fg > 18'd256)     mult_q8 = 9'd256;
        else                            mult_q8 = prod_fg[8:0];

        c_clamped = (in_c_q == 16'd0) ? 16'd1 : in_c_q;
        c_mult    = (26'(c_clamped) * 26'(mult_q8) + 26'd128) >> 8;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_d_q   <= '0;
            out_c_q   <= '0;
            out_flags <= '0;
            out_sof   <= 1'b0;
            out_eol   <= 1'b0;
        end else if (s_clear) begin
            out_valid <= 1'b0;
        end else if (pipe_en) begin
            out_valid <= in_valid;
            out_d_q   <= in_d_q;
            out_c_q   <= (c_mult > 26'd65535) ? 16'd65535 : c_mult[15:0];
            out_flags <= in_flags;
            out_sof   <= in_sof;
            out_eol   <= in_eol;
        end
    end

endmodule
