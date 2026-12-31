// ============================================================================
// File        : ln_clz_lut.sv
// Description : Multiplier-free natural logarithm ln(x) using CLZ priority
//               encoder + 129-entry rounded ln_m_lut (Q0.8) + octave carry.
//               Matches fixed_point.py::_ln_clz_lut_q() bit-for-bit.
// ============================================================================

module ln_clz_lut #(
    parameter int X_W      = 17,           // supports up to c_q + 1024 (66,559)
    parameter int X_FB     = 10,           // 9 for UQ7.9 depth, 10 for UQ6.10 conf+1
    parameter int OUT_W    = 16,           // signed Q4.8 with headroom
    parameter string LUT_FILE = "../hw_golden/luts_mem/ln_m_lut.mem"
) (
    input  logic [X_W-1:0]         x_uint,
    output logic signed [OUT_W-1:0] ln_q8
);

    import gs_calib_pkg::*;

    logic [15:0] ln_m_lut [0:128];
    initial begin
        $readmemh(LUT_FILE, ln_m_lut);
    end

    logic [X_W-1:0] xi;
    int             msb;
    int             frac_raw;
    int             frac_idx;
    logic           carry;
    int             exp_int;
    int             prod;
    int             sum_v;

    always_comb begin
        // Clamp input >= 1
        xi = (x_uint == '0) ? {{(X_W-1){1'b0}}, 1'b1} : x_uint;

        // Priority encoder for MSB position
        msb = 0;
        for (int b = 0; b < X_W; b++) begin
            if (xi[b]) msb = b;
        end

        // Mantissa extraction with round-half-up to 7 fractional bits (128 bins)
        if (msb > 7) begin
            frac_raw = (int'(xi) + (1 << (msb - 8))) >> (msb - 7);
            frac_raw = frac_raw - 128;
        end else if (msb == 7) begin
            frac_raw = int'(xi) - 128;
        end else begin
            frac_raw = (int'(xi) << (7 - msb)) - 128;
        end

        if (frac_raw >= 128) begin
            carry    = 1'b1;
            frac_idx = 0;
        end else begin
            carry = 1'b0;
            if (frac_raw < 0) frac_idx = 0;
            else              frac_idx = frac_raw;
        end

        exp_int = msb - X_FB + (carry ? 1 : 0);
        prod    = exp_int * LN2_Q8;
        sum_v   = prod + int'(ln_m_lut[frac_idx]);
        ln_q8   = OUT_W'(sum_v);
    end

endmodule
