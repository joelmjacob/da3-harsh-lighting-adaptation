// ============================================================================
// File        : ctx_res_block_ii32.sv
// Description : Composable DW-Sep dilated residual block (C_LO=16, DW 3x3 +
//               PW 1x1 + residual add + ReLU6). Static schedule:
//                 - DW: 16 ch x 1 clk/ch (9 parallel mults)
//                 - PW: 16 out_ch x 2 clk/out_ch (8 parallel mults)
//                 - Overlapped => II = 32 lo-res cycles (= II = 8 hi-res!).
//               Matches fixed_point.py BitTrueConfRefiner ctx_blocks bit-for-bit!
// ============================================================================

module ctx_res_block_ii32 #(
    parameter int CH          = 16,
    parameter int DW          = 12,
    parameter int W2_MAX      = 252,
    parameter int DIL         = 1,
    parameter int RS_DW       = 5,
    parameter int RS_PW       = 6,
    parameter int EXTRA_BANKS = 1
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 s_clear,
    input  logic [15:0]          img_w2,
    input  logic [15:0]          img_h2,
    // Weight bank interface (packed buses -> zero vlog-13314 warnings!)
    output logic [3:0]           dw_ch_o,
    input  logic [9*8-1:0]       dw_w_bus,
    input  logic signed [31:0]   dw_b_i,
    output logic [3:0]           pw_oc_o,
    output logic                 pw_half_o,
    input  logic [8*8-1:0]       pw_w_bus,
    input  logic signed [31:0]   pw_b_i,
    // Input lo-res stream
    input  logic                 s_valid,
    output logic                 s_ready,
    input  logic [CH*DW-1:0]     s_data,
    // Output lo-res stream
    output logic                 m_valid,
    input  logic                 m_ready,
    output logic [CH*DW-1:0]     m_data,
    output logic                 overflow_pulse
);

    import gs_calib_pkg::*;

    localparam int BEAT_W = CH * DW;

    logic                win_v, win_r;
    logic [9*BEAT_W-1:0] win_flat;
    logic [15:0]         win_ox, win_oy;
    logic                win_sof, win_eol, win_eof;

    win3x3_dil_gen #(
        .CH         (CH),
        .DW         (DW),
        .W_MAX      (W2_MAX),
        .DIL        (DIL),
        .EXTRA_BANKS(EXTRA_BANKS)
    ) u_win (
        .clk        (clk),
        .rst_n      (rst_n),
        .s_clear    (s_clear),
        .img_w      (img_w2),
        .img_h      (img_h2),
        .s_valid    (s_valid),
        .s_ready    (s_ready),
        .s_data     (s_data),
        .m_valid    (win_v),
        .m_ready    (win_r),
        .m_win_flat (win_flat),
        .m_ox       (win_ox),
        .m_oy       (win_oy),
        .m_sof      (win_sof),
        .m_eol      (win_eol),
        .m_eof      (win_eof)
    );

    // Stage A: DW 3x3 (16 cycles, 9 mults)
    logic                dw_busy;
    logic [3:0]          dw_ch;
    logic [9*BEAT_W-1:0] dw_win_r;
    logic [BEAT_W-1:0]   dw_res_r;      // center tap h_lo saved for residual add!
    logic [DW-1:0]       dw_out_r [0:CH-1];
    logic                dw_done_full;  // handshake to Stage B

    // Stage B: PW 1x1 + residual add + ReLU6 (32 cycles, 8 mults)
    logic                pw_busy;
    logic [3:0]          pw_oc;
    logic                pw_half;
    logic signed [ACC_W-1:0] pw_acc_p0;
    logic [DW-1:0]       pw_dw_buf [0:CH-1];
    logic [BEAT_W-1:0]   pw_res_buf;
    logic [BEAT_W-1:0]   pw_work_r;
    logic [BEAT_W-1:0]   pw_out_r;
    logic                pw_out_v;

    assign dw_ch_o   = dw_ch;
    assign pw_oc_o   = pw_oc;
    assign pw_half_o = pw_half;

    assign win_r   = (!dw_busy && !dw_done_full);
    assign m_valid = pw_out_v;
    assign m_data  = pw_out_r;

    // DW combinational MAC (9 parallel INT8 x INT12)
    logic signed [ACC_W-1:0] dw_acc_c;
    logic signed [ACC_W-1:0] dw_rq_c;
    logic                    dw_ovf_c;
    logic signed [DW-1:0]    dw_tap;
    logic signed [ACC_W-1:0] dw_prod;

    always_comb begin
        dw_acc_c = dw_b_i[ACC_W-1:0];
        dw_ovf_c = (dw_b_i > 32'sd8388607) || (dw_b_i < -32'sd8388608);
        for (int k = 0; k < 9; k++) begin
            dw_tap   = $signed(dw_win_r[(k*CH + int'(dw_ch))*DW +: DW]);
            dw_prod  = ACC_W'(dw_tap) * ACC_W'($signed(dw_w_bus[k*8 +: 8]));
            dw_acc_c = dw_acc_c + dw_prod;
        end
        dw_rq_c = rshift_round_sat_fn(dw_acc_c, RS_DW, ACC_W'(RELU6_LO), ACC_W'(RELU6_HI));
    end

    // PW combinational partial sum (8 parallel INT8 x INT12)
    logic signed [ACC_W-1:0] pw_psum_c;
    logic signed [ACC_W-1:0] pw_tot_c;
    logic signed [ACC_W-1:0] pw_lin_c;
    logic signed [ACC_W-1:0] pw_res_ch_c;
    logic signed [ACC_W-1:0] pw_sum_c;
    logic signed [DW-1:0]    pw_final_c;
    logic                    pw_ovf_c;

    always_comb begin
        pw_psum_c = '0;
        for (int j = 0; j < 8; j++) begin
            pw_psum_c = pw_psum_c + ACC_W'($signed(pw_dw_buf[int'(pw_half)*8 + j])) * ACC_W'($signed(pw_w_bus[j*8 +: 8]));
        end
        pw_tot_c    = pw_acc_p0 + pw_psum_c;
        pw_ovf_c    = (pw_b_i > 32'sd8388607) || (pw_b_i < -32'sd8388608);
        // Lossless pre-add clamp [-2048, +2047] (proven invariant for ReLU6 h_lo in [0,1536])
        pw_lin_c    = rshift_round_sat_fn(pw_tot_c, RS_PW, ACC_W'(ACT_LO), ACC_W'(ACT_HI));
        pw_res_ch_c = ACC_W'($signed(pw_res_buf[int'(pw_oc)*DW +: DW]));
        pw_sum_c    = pw_res_ch_c + pw_lin_c;
        if (pw_sum_c < ACC_W'(RELU6_LO))      pw_final_c = RELU6_LO;
        else if (pw_sum_c > ACC_W'(RELU6_HI)) pw_final_c = RELU6_HI;
        else                                 pw_final_c = pw_sum_c[DW-1:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dw_busy        <= 1'b0;
            dw_ch          <= '0;
            dw_win_r       <= '0;
            dw_res_r       <= '0;
            dw_done_full   <= 1'b0;
            pw_busy        <= 1'b0;
            pw_oc          <= '0;
            pw_half        <= 1'b0;
            pw_acc_p0      <= '0;
            pw_res_buf     <= '0;
            pw_work_r      <= '0;
            pw_out_r       <= '0;
            pw_out_v       <= 1'b0;
            overflow_pulse <= 1'b0;
            for (int c = 0; c < CH; c++) begin
                dw_out_r[c]  <= '0;
                pw_dw_buf[c] <= '0;
            end
        end else if (s_clear) begin
            dw_busy        <= 1'b0;
            dw_ch          <= '0;
            dw_done_full   <= 1'b0;
            pw_busy        <= 1'b0;
            pw_oc          <= '0;
            pw_half        <= 1'b0;
            pw_out_v       <= 1'b0;
            overflow_pulse <= 1'b0;
        end else begin
            overflow_pulse <= 1'b0;

            if (pw_out_v && m_ready)
                pw_out_v <= 1'b0;

            // ---- Stage A: DW 3x3 (zero-bubble reload + immediate DW->PW handoff!) ----
            if (dw_busy) begin
                dw_out_r[dw_ch] <= dw_rq_c[DW-1:0];
                if (dw_ovf_c) overflow_pulse <= 1'b1;
                if (dw_ch == 4'd15) begin
                    dw_busy      <= 1'b0;
                    dw_ch        <= 4'd0;
                    dw_done_full <= 1'b1;
                end else begin
                    dw_ch <= dw_ch + 4'd1;
                end
            end else if (win_v && win_r) begin
                dw_busy  <= 1'b1;
                dw_ch    <= 4'd0;
                dw_win_r <= win_flat;
                dw_res_r <= win_flat[4*BEAT_W +: BEAT_W]; // center pixel (ky=1, kx=1)
            end

            // ---- Transfer DW -> PW (when PW idle, OR back-to-back on PW's final cycle!) ----
            if ((!pw_busy && dw_done_full && (!pw_out_v || m_ready)) ||
                (pw_busy && pw_oc == 4'd15 && pw_half == 1'b1 && (!pw_out_v || m_ready) && dw_done_full)) begin
                for (int c = 0; c < CH; c++) pw_dw_buf[c] <= dw_out_r[c];
                pw_res_buf   <= dw_res_r;
                pw_busy      <= 1'b1;
                pw_oc        <= 4'd0;
                pw_half      <= 1'b0;
                dw_done_full <= 1'b0;
            end

            // ---- Stage B: PW 1x1 + Residual Add + ReLU6 ----
            if (pw_busy) begin
                if (pw_half == 1'b0) begin
                    pw_acc_p0 <= pw_b_i[ACC_W-1:0] + pw_psum_c;
                    if (pw_ovf_c) overflow_pulse <= 1'b1;
                    pw_half <= 1'b1;
                end else begin
                    if (pw_oc == 4'd15) begin
                        // Atomic commit from pw_work_r -> pw_out_r (zero overwrite under backpressure!)
                        if (!pw_out_v || m_ready) begin
                            pw_out_r <= {pw_final_c, pw_work_r[15*DW-1:0]};
                            pw_half  <= 1'b0;
                            pw_oc    <= 4'd0;
                            pw_out_v <= 1'b1;
                            if (!dw_done_full)
                                pw_busy <= 1'b0;
                        end
                    end else begin
                        pw_work_r[int'(pw_oc)*DW +: DW] <= pw_final_c;
                        pw_half <= 1'b0;
                        pw_oc   <= pw_oc + 4'd1;
                    end
                end
            end
        end
    end

endmodule
