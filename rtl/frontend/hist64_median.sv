// ============================================================================
// File        : hist64_median.sv
// Description : Streaming 64-bin power-of-2 log-depth histogram median estimator.
//               - Bins cover [-3.0, +5.0) in Q4.8 with bin_w = 0.125 = 2^-3
//                 (index = (clamp(ln_d, -768, 1279) + 768) >> 5, zero multipliers!)
//               - On frame EOF pulse, scans 64 bins in 64 cycles (0.32 us @ 200MHz),
//                 finds lower median (N-1)/2 + 1, emits signed Q4.8 bin center,
//                 clears bins for the next frame, and asserts ref_valid.
// ============================================================================

module hist64_median (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               s_clear,
    input  logic               pix_valid,
    input  logic signed [15:0] ln_d_q8,
    input  logic               frame_eof,
    output logic               ref_valid,
    output logic signed [15:0] ref_log_d_q8,
    output logic               scanning
);

    import gs_calib_pkg::*;

    logic [19:0] hist_bins [0:HIST_BINS-1]; // max count 504*504 = 254,016 (fits in 18b)
    logic [19:0] pix_cnt;

    logic        scan_en;
    logic [5:0]  scan_idx;
    logic [19:0] cum_sum;
    logic [19:0] target_cnt;
    logic        found;
    logic signed [15:0] med_q8;

    // Bin index mapping (exact shift >> 5)
    logic signed [15:0] ln_clamped;
    logic [15:0]        ln_shifted;
    logic [5:0]         bin_idx;
    logic [19:0]        next_sum;
    logic [19:0]        total_n;

    always_comb begin
        if (ln_d_q8 < HIST_LO_Q8)      ln_clamped = HIST_LO_Q8;
        else if (ln_d_q8 > HIST_HI_Q8) ln_clamped = HIST_HI_Q8;
        else                           ln_clamped = ln_d_q8;

        ln_shifted = 16'(ln_clamped - HIST_LO_Q8); // 0..2047
        bin_idx    = ln_shifted[10:5];             // >> 5 -> 0..63
        next_sum   = cum_sum + hist_bins[scan_idx];
        total_n    = pix_valid ? (pix_cnt + 20'd1) : pix_cnt;
    end

    assign scanning = scan_en;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < HIST_BINS; i++) hist_bins[i] <= '0;
            pix_cnt      <= '0;
            scan_en      <= 1'b0;
            scan_idx     <= '0;
            cum_sum      <= '0;
            target_cnt   <= '0;
            found        <= 1'b0;
            med_q8       <= '0;
            ref_valid    <= 1'b0;
            ref_log_d_q8 <= '0;
        end else if (s_clear) begin
            for (int i = 0; i < HIST_BINS; i++) hist_bins[i] <= '0;
            pix_cnt      <= '0;
            scan_en      <= 1'b0;
            scan_idx     <= '0;
            cum_sum      <= '0;
            found        <= 1'b0;
            ref_valid    <= 1'b0;
        end else if (scan_en) begin
            if (!found && (next_sum >= target_cnt)) begin
                // Bin center: -3.0 + (2*idx + 1)/16 in Q4.8 = -768 + ((2*idx+1) << 4)
                med_q8 <= HIST_LO_Q8 + $signed({5'b0, scan_idx, 1'b1, 4'b0});
                found  <= 1'b1;
            end
            cum_sum        <= next_sum;
            hist_bins[scan_idx] <= '0; // Clear bin on the fly during scan!

            if (scan_idx == 6'd63) begin
                scan_en      <= 1'b0;
                scan_idx     <= '0;
                pix_cnt      <= '0;
                ref_valid    <= 1'b1;
                if (!found && (next_sum >= target_cnt))
                    ref_log_d_q8 <= HIST_LO_Q8 + $signed({5'b0, scan_idx, 1'b1, 4'b0});
                else
                    ref_log_d_q8 <= med_q8;
            end else begin
                scan_idx <= scan_idx + 6'd1;
            end
        end else begin
            if (pix_valid) begin
                hist_bins[bin_idx] <= hist_bins[bin_idx] + 20'd1;
                pix_cnt       <= pix_cnt + 20'd1;
            end
            if (frame_eof) begin
                target_cnt <= ((total_n - 20'd1) >> 1) + 20'd1;
                cum_sum    <= '0;
                found      <= 1'b0;
                scan_idx   <= '0;
                scan_en    <= 1'b1;
            end
        end
    end

endmodule
