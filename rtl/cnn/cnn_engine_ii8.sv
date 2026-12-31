// ============================================================================
// File        : cnn_engine_ii8.sv
// Description : Hardened Mode 2 streaming CNN datapath (W8A12_Q4.8, 0 DDR barriers):
//                 x6 -> stem(3x3, II=8, 2-stage pipelined MAC->RQ for Fmax)
//                    -> down(2x2 s=2, II=32)
//                    -> ctx0(d=1) -> ctx1(d=2) -> ctx2(d=4) -> ctx3(d=6)
//                    -> bilinear_2x_up (0 DSPs, raster order, odd H/W crop)
//                    -> concat(x6_delayed, h_up)
//                    -> fuse(1x1, II=8, 2-stage pipelined MAC->RQ for Fmax)
//                    -> conf_head(1x1, II=8) -> exp_p2_lut -> c_out, d_out
//               Parameters:
//                 - SKIP_ROWS_CAP      : measured peak=40.00 rows (default 42)
//                 - EXTRA_BANKS        : 1=bubble-free (2*DIL+2), 0=tighter BRAM
//                 - INCLUDE_DEPTH_FIFO : 1=self-aligned d_q inside IP, 0=save 16b/px
//               Bit-exact (0-LSB error!) vs hw_refiner/fixed_point.py.
// ============================================================================

module cnn_engine_ii8 #(
    parameter int H_MAX              = 504,
    parameter int W_MAX              = 504,
    parameter int SKIP_ROWS_CAP      = 42,
    parameter int EXTRA_BANKS        = 1,
    parameter int INCLUDE_DEPTH_FIFO = 1,
    parameter string W_MEM_DIR       = "../hw_golden/weights_mem",
    parameter string EXP_FILE        = "../hw_golden/luts_mem/exp_p2_lut.mem"
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        s_clear,
    input  logic [15:0] img_w,
    input  logic [15:0] img_h,
    // Runtime weight loader port (CSR 0x1C/0x20)
    input  logic        w_wr_en,
    input  logic [11:0] w_wr_addr,
    input  logic [31:0] w_wr_data,
    // Input x6 (6 x INT12 Q4.8) + sideband {flags[3:0], d_q[15:0], c_q[15:0]}
    input  logic        s_valid,
    output logic        s_ready,
    input  logic [71:0] s_x6,
    input  logic [35:0] s_sideband,
    // Output {flags[3:0], d_out[15:0], c_out[15:0]} (d_out=0 when INCLUDE_DEPTH_FIFO=0)
    output logic        m_valid,
    input  logic        m_ready,
    output logic [35:0] m_data,
    output logic        m_sof,
    output logic        m_eol,
    output logic        m_eof,
    output logic        overflow_sticky
);

    import gs_calib_pkg::*;

    localparam int W2_MAX     = W_MAX / 2;
    localparam int SKIP_DEPTH = SKIP_ROWS_CAP * W_MAX;
    localparam int SB_W       = (INCLUDE_DEPTH_FIFO != 0) ? 36 : 20; // {flags,c_q} = 20b if d_q excluded
    localparam int FIFO_W     = 72 + SB_W;                           // 108b or 92b

    logic [15:0] w2, h2;
    assign w2 = (img_w + 16'd1) >> 1;
    assign h2 = (img_h + 16'd1) >> 1;

    // ------------------------------------------------------------------------
    // exp_p2_lut ROM (257 x 16b UQ4.12 over [-2.5, +1.5], step=1/64)
    // ------------------------------------------------------------------------
    logic [15:0] exp_p2_lut [0:256];
    initial begin
        $readmemh(EXP_FILE, exp_p2_lut);
    end

    // ------------------------------------------------------------------------
    // Weight bank (100% packed vector ports)
    // ------------------------------------------------------------------------
    logic [2:0]          stem_oc;
    logic [54*8-1:0]     stem_w_bus;
    logic signed [31:0]  stem_b;
    logic [3:0]          down_oc;
    logic                down_ky;
    logic [16*8-1:0]     down_w_bus;
    logic signed [31:0]  down_b;
    logic [3:0]          ctx0_dw_ch, ctx1_dw_ch, ctx2_dw_ch, ctx3_dw_ch;
    logic [9*8-1:0]      ctx0_dw_w_bus, ctx1_dw_w_bus, ctx2_dw_w_bus, ctx3_dw_w_bus;
    logic signed [31:0]  ctx0_dw_b, ctx1_dw_b, ctx2_dw_b, ctx3_dw_b;
    logic [3:0]          ctx0_pw_oc, ctx1_pw_oc, ctx2_pw_oc, ctx3_pw_oc;
    logic                ctx0_pw_half, ctx1_pw_half, ctx2_pw_half, ctx3_pw_half;
    logic [8*8-1:0]      ctx0_pw_w_bus, ctx1_pw_w_bus, ctx2_pw_w_bus, ctx3_pw_w_bus;
    logic signed [31:0]  ctx0_pw_b, ctx1_pw_b, ctx2_pw_b, ctx3_pw_b;
    logic [2:0]          fuse_oc;
    logic [22*8-1:0]     fuse_w_bus;
    logic signed [31:0]  fuse_b;
    logic [2:0]          head_ic;
    logic signed [7:0]   head_w;
    logic signed [31:0]  head_b;

    cnn_weight_bank #(.W_MEM_DIR(W_MEM_DIR)) u_wbank (
        .clk             (clk),
        .wr_en           (w_wr_en),
        .wr_addr         (w_wr_addr),
        .wr_data         (w_wr_data),
        .stem_oc         (stem_oc),   .stem_w_bus    (stem_w_bus),    .stem_b    (stem_b),
        .down_oc         (down_oc),   .down_ky       (down_ky),       .down_w_bus(down_w_bus), .down_b(down_b),
        .ctx_dw_ch_bus   ({ctx3_dw_ch, ctx2_dw_ch, ctx1_dw_ch, ctx0_dw_ch}),
        .ctx0_dw_w_bus   (ctx0_dw_w_bus), .ctx0_dw_b (ctx0_dw_b),
        .ctx1_dw_w_bus   (ctx1_dw_w_bus), .ctx1_dw_b (ctx1_dw_b),
        .ctx2_dw_w_bus   (ctx2_dw_w_bus), .ctx2_dw_b (ctx2_dw_b),
        .ctx3_dw_w_bus   (ctx3_dw_w_bus), .ctx3_dw_b (ctx3_dw_b),
        .ctx_pw_oc_bus   ({ctx3_pw_oc, ctx2_pw_oc, ctx1_pw_oc, ctx0_pw_oc}),
        .ctx_pw_half_bus ({ctx3_pw_half, ctx2_pw_half, ctx1_pw_half, ctx0_pw_half}),
        .ctx0_pw_w_bus   (ctx0_pw_w_bus), .ctx0_pw_b (ctx0_pw_b),
        .ctx1_pw_w_bus   (ctx1_pw_w_bus), .ctx1_pw_b (ctx1_pw_b),
        .ctx2_pw_w_bus   (ctx2_pw_w_bus), .ctx2_pw_b (ctx2_pw_b),
        .ctx3_pw_w_bus   (ctx3_pw_w_bus), .ctx3_pw_b (ctx3_pw_b),
        .fuse_oc         (fuse_oc),   .fuse_w_bus    (fuse_w_bus),    .fuse_b    (fuse_b),
        .head_ic         (head_ic),   .head_w        (head_w),        .head_b    (head_b)
    );

    // ------------------------------------------------------------------------
    // Fork input x6 to BOTH stem window AND skip/sideband FIFO in lockstep
    // ------------------------------------------------------------------------
    logic stem_win_s_ready, skip_s_ready;
    assign s_ready = stem_win_s_ready && skip_s_ready;
    logic in_fire;
    assign in_fire = s_valid && s_ready;

    logic [FIFO_W-1:0] skip_s_data, skip_m_data;
    logic              skip_m_valid, skip_m_ready;
    logic [$clog2(SKIP_DEPTH+1)-1:0] skip_cnt;

    generate
        if (INCLUDE_DEPTH_FIFO != 0) begin : gen_sb_full
            assign skip_s_data = {s_x6, s_sideband};
        end else begin : gen_sb_nod
            assign skip_s_data = {s_x6, s_sideband[35:32], s_sideband[15:0]};
        end
    endgenerate

    stream_fifo #(
        .DATA_W(FIFO_W),
        .DEPTH (SKIP_DEPTH)
    ) u_skip_fifo (
        .clk     (clk),
        .rst_n   (rst_n),
        .s_clear (s_clear),
        .s_valid (in_fire),
        .s_ready (skip_s_ready),
        .s_data  (skip_s_data),
        .m_valid (skip_m_valid),
        .m_ready (skip_m_ready),
        .m_data  (skip_m_data),
        .count   (skip_cnt)
    );

    logic [71:0] skip_x6_out;
    logic [35:0] skip_sb_out;
    generate
        if (INCLUDE_DEPTH_FIFO != 0) begin : gen_sb_unp_full
            assign skip_x6_out = skip_m_data[107:36];
            assign skip_sb_out = skip_m_data[35:0];
        end else begin : gen_sb_unp_nod
            assign skip_x6_out = skip_m_data[91:20];
            assign skip_sb_out = {skip_m_data[19:16], 16'd0, skip_m_data[15:0]};
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 1. Stem: 3x3 (6->8, replicate) -> ReLU6 (54 MACs, 2-stage MAC->RQ, II=8!)
    // ------------------------------------------------------------------------
    logic         sw_v, sw_r;
    logic [647:0] sw_flat;
    logic [15:0]  sw_ox, sw_oy;
    logic         sw_sof, sw_eol, sw_eof;

    win3x3_dil_gen #(.CH(6), .DW(12), .W_MAX(W_MAX), .DIL(1), .EXTRA_BANKS(EXTRA_BANKS)) u_stem_win (
        .clk        (clk), .rst_n(rst_n), .s_clear(s_clear),
        .img_w      (img_w), .img_h(img_h),
        .s_valid    (in_fire), .s_ready(stem_win_s_ready), .s_data(s_x6),
        .m_valid    (sw_v), .m_ready(sw_r), .m_win_flat(sw_flat),
        .m_ox       (sw_ox), .m_oy(sw_oy), .m_sof(sw_sof), .m_eol(sw_eol), .m_eof(sw_eof)
    );

    logic                    stem_busy, stem_out_v, stem_out_r;
    logic [647:0]            stem_win_r;
    logic [83:0]             stem_work_r;
    logic [95:0]             stem_out_r_d;
    // Stage 2 pipeline register decouples 54-input adder tree from rshift_round_sat (Fmax!)
    logic                    stem_p1_v;
    logic [2:0]              stem_p1_oc;
    logic signed [ACC_W-1:0] stem_acc_r;
    logic                    stem_p1_ovf;
    logic                    stem_p1_stall;

    assign stem_p1_stall = stem_p1_v && (stem_p1_oc == 3'd7) && (stem_out_v && !stem_out_r);
    assign sw_r          = (!stem_p1_stall) && (!stem_busy || (stem_oc == 3'd7));

    logic signed [ACC_W-1:0] stem_acc_c, stem_rq_c;
    logic                    stem_ovf_c;
    always_comb begin
        stem_acc_c = stem_b[ACC_W-1:0];
        stem_ovf_c = (stem_b > 32'sd8388607) || (stem_b < -32'sd8388608);
        for (int ic = 0; ic < 6; ic++) begin
            for (int k = 0; k < 9; k++) begin
                stem_acc_c = stem_acc_c
                           + ACC_W'($signed(stem_win_r[(k*6 + ic)*12 +: 12]))
                           * ACC_W'($signed(stem_w_bus[(ic*9 + k)*8 +: 8]));
            end
        end
        stem_rq_c = rshift_round_sat_fn(stem_acc_r, RS_STEM, ACC_W'(RELU6_LO), ACC_W'(RELU6_HI));
    end

    // ------------------------------------------------------------------------
    // 2. Down: 2x2 s=2 (8->16, odd H/W replicate) -> ReLU6 (16 MACs, II=32!)
    // ------------------------------------------------------------------------
    logic         dw2_v, dw2_r;
    logic [383:0] dw2_flat;
    logic [15:0]  dw2_lx, dw2_ly;
    logic         dw2_eof;

    win2x2_s2_gen #(.CH(8), .DW(12), .W_MAX(W_MAX)) u_down_win (
        .clk        (clk), .rst_n(rst_n), .s_clear(s_clear),
        .img_w      (img_w), .img_h(img_h),
        .s_valid    (stem_out_v), .s_ready(stem_out_r), .s_data(stem_out_r_d),
        .m_valid    (dw2_v), .m_ready(dw2_r), .m_win_flat(dw2_flat),
        .m_lx       (dw2_lx), .m_ly(dw2_ly), .m_eof(dw2_eof)
    );

    logic                    down_busy, down_out_v, down_out_r;
    logic [383:0]            down_win_r;
    logic [179:0]            down_work_r;
    logic [191:0]            down_out_d;
    logic signed [ACC_W-1:0] down_acc_p0;
    assign dw2_r = (!down_out_v || down_out_r) && (!down_busy || (down_oc == 4'd15 && down_ky == 1'b1));

    logic signed [ACC_W-1:0] down_psum_c, down_tot_c, down_rq_c;
    logic                    down_ovf_c;
    always_comb begin
        down_psum_c = '0;
        down_ovf_c  = (down_b > 32'sd8388607) || (down_b < -32'sd8388608);
        for (int ic = 0; ic < 8; ic++) begin
            for (int kx = 0; kx < 2; kx++) begin
                down_psum_c = down_psum_c
                            + ACC_W'($signed(down_win_r[((int'(down_ky)*2 + kx)*8 + ic)*12 +: 12]))
                            * ACC_W'($signed(down_w_bus[(ic*2 + kx)*8 +: 8]));
            end
        end
        down_tot_c = down_acc_p0 + down_psum_c;
        down_rq_c  = rshift_round_sat_fn(down_tot_c, RS_DOWN, ACC_W'(RELU6_LO), ACC_W'(RELU6_HI));
    end

    // ------------------------------------------------------------------------
    // 3. Four cascaded DW-sep dilated residual blocks: d = (1, 2, 4, 6)
    // ------------------------------------------------------------------------
    logic         c0_v, c0_r, c1_v, c1_r, c2_v, c2_r, c3_v, c3_r;
    logic [191:0] c0_d, c1_d, c2_d, c3_d;
    logic         ovf_c0, ovf_c1, ovf_c2, ovf_c3;

    ctx_res_block_ii32 #(.CH(16), .DW(12), .W2_MAX(W2_MAX), .DIL(1), .RS_DW(RS_CTX0_DW), .RS_PW(RS_CTX0_PW), .EXTRA_BANKS(EXTRA_BANKS)) u_ctx0 (
        .clk(clk), .rst_n(rst_n), .s_clear(s_clear), .img_w2(w2), .img_h2(h2),
        .dw_ch_o(ctx0_dw_ch), .dw_w_bus(ctx0_dw_w_bus), .dw_b_i(ctx0_dw_b),
        .pw_oc_o(ctx0_pw_oc), .pw_half_o(ctx0_pw_half), .pw_w_bus(ctx0_pw_w_bus), .pw_b_i(ctx0_pw_b),
        .s_valid(down_out_v), .s_ready(down_out_r), .s_data(down_out_d),
        .m_valid(c0_v), .m_ready(c0_r), .m_data(c0_d), .overflow_pulse(ovf_c0)
    );

    ctx_res_block_ii32 #(.CH(16), .DW(12), .W2_MAX(W2_MAX), .DIL(2), .RS_DW(RS_CTX1_DW), .RS_PW(RS_CTX1_PW), .EXTRA_BANKS(EXTRA_BANKS)) u_ctx1 (
        .clk(clk), .rst_n(rst_n), .s_clear(s_clear), .img_w2(w2), .img_h2(h2),
        .dw_ch_o(ctx1_dw_ch), .dw_w_bus(ctx1_dw_w_bus), .dw_b_i(ctx1_dw_b),
        .pw_oc_o(ctx1_pw_oc), .pw_half_o(ctx1_pw_half), .pw_w_bus(ctx1_pw_w_bus), .pw_b_i(ctx1_pw_b),
        .s_valid(c0_v), .s_ready(c0_r), .s_data(c0_d),
        .m_valid(c1_v), .m_ready(c1_r), .m_data(c1_d), .overflow_pulse(ovf_c1)
    );

    ctx_res_block_ii32 #(.CH(16), .DW(12), .W2_MAX(W2_MAX), .DIL(4), .RS_DW(RS_CTX2_DW), .RS_PW(RS_CTX2_PW), .EXTRA_BANKS(EXTRA_BANKS)) u_ctx2 (
        .clk(clk), .rst_n(rst_n), .s_clear(s_clear), .img_w2(w2), .img_h2(h2),
        .dw_ch_o(ctx2_dw_ch), .dw_w_bus(ctx2_dw_w_bus), .dw_b_i(ctx2_dw_b),
        .pw_oc_o(ctx2_pw_oc), .pw_half_o(ctx2_pw_half), .pw_w_bus(ctx2_pw_w_bus), .pw_b_i(ctx2_pw_b),
        .s_valid(c1_v), .s_ready(c1_r), .s_data(c1_d),
        .m_valid(c2_v), .m_ready(c2_r), .m_data(c2_d), .overflow_pulse(ovf_c2)
    );

    ctx_res_block_ii32 #(.CH(16), .DW(12), .W2_MAX(W2_MAX), .DIL(6), .RS_DW(RS_CTX3_DW), .RS_PW(RS_CTX3_PW), .EXTRA_BANKS(EXTRA_BANKS)) u_ctx3 (
        .clk(clk), .rst_n(rst_n), .s_clear(s_clear), .img_w2(w2), .img_h2(h2),
        .dw_ch_o(ctx3_dw_ch), .dw_w_bus(ctx3_dw_w_bus), .dw_b_i(ctx3_dw_b),
        .pw_oc_o(ctx3_pw_oc), .pw_half_o(ctx3_pw_half), .pw_w_bus(ctx3_pw_w_bus), .pw_b_i(ctx3_pw_b),
        .s_valid(c2_v), .s_ready(c2_r), .s_data(c2_d),
        .m_valid(c3_v), .m_ready(c3_r), .m_data(c3_d), .overflow_pulse(ovf_c3)
    );

    // ------------------------------------------------------------------------
    // 4. 2x Bilinear Upsample (shift-add {9,3,3,1}/16, 0 DSPs, exact raster)
    // ------------------------------------------------------------------------
    logic         up_v, up_r;
    logic [191:0] up_d;
    logic [15:0]  up_ox, up_oy;
    logic         up_eof;

    bilinear_2x_up #(.CH(16), .DW(12), .W_MAX(W_MAX), .W2_MAX(W2_MAX), .EXTRA_BANKS(EXTRA_BANKS)) u_up (
        .clk(clk), .rst_n(rst_n), .s_clear(s_clear),
        .img_w(img_w), .img_h(img_h),
        .s_valid(c3_v), .s_ready(c3_r), .s_data(c3_d),
        .m_valid(up_v), .m_ready(up_r), .m_data(up_d),
        .m_ox(up_ox), .m_oy(up_oy), .m_eof(up_eof)
    );

    // ------------------------------------------------------------------------
    // 5. Fuse (1x1, 22->8, 2-stage MAC->RQ, II=8) + Conf Head + exp_p2_lut
    // ------------------------------------------------------------------------
    logic                    fuse_busy;
    logic [263:0]            fuse_in_r;
    logic [35:0]             fuse_sb_r, fuse_p1_sb, fuse_done_sb;
    logic [15:0]             fuse_ox_r, fuse_oy_r, fuse_p1_ox, fuse_p1_oy, fuse_done_ox, fuse_done_oy;
    logic                    fuse_p1_v, fuse_p1_ovf, fuse_p1_stall;
    logic [2:0]              fuse_p1_oc;
    logic signed [ACC_W-1:0] fuse_acc_r;
    logic [11:0]             fuse_out_r [0:7];
    logic                    fuse_done;

    logic                    head_busy;
    logic [11:0]             head_in_r [0:7];
    logic [35:0]             head_sb_r;
    logic [15:0]             head_ox_r, head_oy_r;
    logic signed [ACC_W-1:0] head_acc_r;

    logic                    out_v_r;
    logic [35:0]             out_d_r;
    logic [15:0]             out_ox_r, out_oy_r;

    // Stall fuse pipeline stage 2 if last channel waits for head to grab previous fuse_done
    assign fuse_p1_stall = fuse_p1_v && (fuse_p1_oc == 3'd7) && fuse_done;
    logic fuse_can_load;
    assign fuse_can_load = (!fuse_p1_stall) && (!fuse_busy || (fuse_oc == 3'd7));
    assign up_r          = fuse_can_load && skip_m_valid;
    assign skip_m_ready  = fuse_can_load && up_v;

    logic signed [ACC_W-1:0] fuse_acc_c, fuse_rq_c;
    logic                    fuse_ovf_c;
    always_comb begin
        fuse_acc_c = fuse_b[ACC_W-1:0];
        fuse_ovf_c = (fuse_b > 32'sd8388607) || (fuse_b < -32'sd8388608);
        for (int ic = 0; ic < 22; ic++) begin
            fuse_acc_c = fuse_acc_c
                       + ACC_W'($signed(fuse_in_r[ic*12 +: 12]))
                       * ACC_W'($signed(fuse_w_bus[ic*8 +: 8]));
        end
        fuse_rq_c = rshift_round_sat_fn(fuse_acc_r, RS_FUSE, ACC_W'(RELU6_LO), ACC_W'(RELU6_HI));
    end

    logic signed [ACC_W-1:0] head_step_c, head_logit_c;
    logic                    head_ovf_c;
    logic signed [15:0]      exp_idx_c;
    logic [15:0]             exp_mult_q12;
    logic [15:0]             sb_d_q, sb_c_q, sb_c_clamped;
    logic [3:0]              sb_flags;
    logic [31:0]             conf_prod;
    logic [15:0]             conf_out_c;

    always_comb begin
        head_ovf_c   = (head_b > 32'sd8388607) || (head_b < -32'sd8388608);
        head_step_c  = ((head_ic == 3'd0) ? head_b[ACC_W-1:0] : head_acc_r)
                     + ACC_W'($signed(head_in_r[head_ic])) * ACC_W'(head_w);
        head_logit_c = rshift_round_sat_fn(head_step_c, RS_CONF_HEAD, ACC_W'(CLOGIT_LO), ACC_W'(CLOGIT_HI));
        exp_idx_c    = 16'((head_logit_c - ACC_W'(CLOGIT_LO) + 24'sd8) >>> 4);
        if (exp_idx_c < 16'sd0)        exp_mult_q12 = exp_p2_lut[0];
        else if (exp_idx_c > 16'sd256) exp_mult_q12 = exp_p2_lut[256];
        else                           exp_mult_q12 = exp_p2_lut[exp_idx_c[8:0]];

        sb_flags     = head_sb_r[35:32];
        sb_d_q       = head_sb_r[31:16];
        sb_c_q       = head_sb_r[15:0];
        sb_c_clamped = (sb_c_q == 16'd0) ? 16'd1 : sb_c_q;
        conf_prod    = (32'(sb_c_clamped) * 32'(exp_mult_q12) + 32'd2048) >> 12;
        conf_out_c   = (conf_prod > 32'd65535) ? 16'd65535 : conf_prod[15:0];
    end

    assign m_valid = out_v_r;
    assign m_data  = out_d_r;
    assign m_sof   = out_v_r && (out_ox_r == 16'd0) && (out_oy_r == 16'd0);
    assign m_eol   = out_v_r && (out_ox_r == (img_w - 16'd1));
    assign m_eof   = out_v_r && (out_ox_r == (img_w - 16'd1)) && (out_oy_r == (img_h - 16'd1));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            stem_busy <= 1'b0; stem_oc <= '0; stem_win_r <= '0; stem_work_r <= '0; stem_out_v <= 1'b0; stem_out_r_d <= '0;
            stem_p1_v <= 1'b0; stem_p1_oc <= '0; stem_acc_r <= '0; stem_p1_ovf <= 1'b0;
            down_busy <= 1'b0; down_oc <= '0; down_ky <= 1'b0; down_win_r <= '0; down_work_r <= '0; down_acc_p0 <= '0; down_out_v <= 1'b0; down_out_d <= '0;
            fuse_busy <= 1'b0; fuse_oc <= '0; fuse_in_r <= '0; fuse_sb_r <= '0; fuse_ox_r <= '0; fuse_oy_r <= '0;
            fuse_p1_v <= 1'b0; fuse_p1_oc <= '0; fuse_acc_r <= '0; fuse_p1_ovf <= 1'b0;
            fuse_p1_sb <= '0; fuse_p1_ox <= '0; fuse_p1_oy <= '0;
            fuse_done <= 1'b0; fuse_done_sb <= '0; fuse_done_ox <= '0; fuse_done_oy <= '0;
            head_busy <= 1'b0; head_ic <= '0; head_sb_r <= '0; head_ox_r <= '0; head_oy_r <= '0; head_acc_r <= '0;
            out_v_r <= 1'b0; out_d_r <= '0; out_ox_r <= '0; out_oy_r <= '0;
            overflow_sticky <= 1'b0;
            for (int c = 0; c < 8; c++) begin
                fuse_out_r[c] <= '0;
                head_in_r[c]  <= '0;
            end
        end else if (s_clear) begin
            stem_busy <= 1'b0; stem_oc <= '0; stem_out_v <= 1'b0; stem_p1_v <= 1'b0;
            down_busy <= 1'b0; down_oc <= '0; down_ky <= 1'b0; down_out_v <= 1'b0;
            fuse_busy <= 1'b0; fuse_oc <= '0; fuse_p1_v <= 1'b0; fuse_done <= 1'b0;
            head_busy <= 1'b0; head_ic <= '0;
            out_v_r   <= 1'b0;
            overflow_sticky <= 1'b0;
        end else begin
            if (ovf_c0 || ovf_c1 || ovf_c2 || ovf_c3)
                overflow_sticky <= 1'b1;

            // ---- Stem Stage 2: Registered accumulator -> round_shift_sat -> atomic commit ----
            if (stem_out_v && stem_out_r) stem_out_v <= 1'b0;
            if (stem_p1_v && !stem_p1_stall) begin
                if (stem_p1_ovf) overflow_sticky <= 1'b1;
                if (stem_p1_oc == 3'd7) begin
                    stem_out_r_d <= {stem_rq_c[11:0], stem_work_r};
                    stem_out_v   <= 1'b1;
                end else begin
                    stem_work_r[int'(stem_p1_oc)*12 +: 12] <= stem_rq_c[11:0];
                end
                stem_p1_v <= 1'b0;
            end

            // ---- Stem Stage 1: 54-input MAC tree -> register stem_acc_r ----
            if (!stem_p1_stall) begin
                if (stem_busy) begin
                    stem_p1_v   <= 1'b1;
                    stem_p1_oc  <= stem_oc;
                    stem_acc_r  <= stem_acc_c;
                    stem_p1_ovf <= stem_ovf_c;
                    if (stem_oc == 3'd7) begin
                        stem_oc <= 3'd0;
                        if (sw_v) begin
                            stem_busy  <= 1'b1;
                            stem_win_r <= sw_flat;
                        end else begin
                            stem_busy <= 1'b0;
                        end
                    end else begin
                        stem_oc <= stem_oc + 3'd1;
                    end
                end else if (sw_v && sw_r) begin
                    stem_busy  <= 1'b1;
                    stem_oc    <= 3'd0;
                    stem_win_r <= sw_flat;
                end
            end

            // ---- Down FSM (atomic double-buffer, 0-bubble II = 32 exact) ----
            if (down_out_v && down_out_r) down_out_v <= 1'b0;
            if (down_busy) begin
                if (down_ovf_c) overflow_sticky <= 1'b1;
                if (down_ky == 1'b0) begin
                    down_acc_p0 <= down_b[ACC_W-1:0] + down_psum_c;
                    down_ky     <= 1'b1;
                end else begin
                    if (down_oc == 4'd15) begin
                        if (!down_out_v || down_out_r) begin
                            down_out_d <= {down_rq_c[11:0], down_work_r};
                            down_ky    <= 1'b0;
                            down_oc    <= 4'd0;
                            down_out_v <= 1'b1;
                            if (dw2_v) begin
                                down_busy  <= 1'b1;
                                down_win_r <= dw2_flat;
                            end else begin
                                down_busy <= 1'b0;
                            end
                        end
                    end else begin
                        down_work_r[int'(down_oc)*12 +: 12] <= down_rq_c[11:0];
                        down_ky <= 1'b0;
                        down_oc <= down_oc + 4'd1;
                    end
                end
            end else if (dw2_v && dw2_r) begin
                down_busy  <= 1'b1;
                down_oc    <= 4'd0;
                down_ky    <= 1'b0;
                down_win_r <= dw2_flat;
            end

            // ---- Fuse Stage 2: Registered accumulator -> round_shift_sat -> fuse_out_r ----
            if (fuse_p1_v && !fuse_p1_stall) begin
                if (fuse_p1_ovf) overflow_sticky <= 1'b1;
                fuse_out_r[fuse_p1_oc] <= fuse_rq_c[11:0];
                if (fuse_p1_oc == 3'd7) begin
                    fuse_done    <= 1'b1;
                    fuse_done_sb <= fuse_p1_sb;
                    fuse_done_ox <= fuse_p1_ox;
                    fuse_done_oy <= fuse_p1_oy;
                end
                fuse_p1_v <= 1'b0;
            end

            // ---- Fuse Stage 1: 22-input MAC tree -> register fuse_acc_r ----
            if (!fuse_p1_stall) begin
                if (fuse_busy) begin
                    fuse_p1_v   <= 1'b1;
                    fuse_p1_oc  <= fuse_oc;
                    fuse_acc_r  <= fuse_acc_c;
                    fuse_p1_ovf <= fuse_ovf_c;
                    fuse_p1_sb  <= fuse_sb_r;
                    fuse_p1_ox  <= fuse_ox_r;
                    fuse_p1_oy  <= fuse_oy_r;
                    if (fuse_oc == 3'd7) begin
                        fuse_oc <= 3'd0;
                        if (up_v && up_r) begin
                            fuse_busy <= 1'b1;
                            fuse_in_r <= {up_d, skip_x6_out};
                            fuse_sb_r <= skip_sb_out;
                            fuse_ox_r <= up_ox;
                            fuse_oy_r <= up_oy;
                        end else begin
                            fuse_busy <= 1'b0;
                        end
                    end else begin
                        fuse_oc <= fuse_oc + 3'd1;
                    end
                end else if (up_v && up_r) begin
                    fuse_busy <= 1'b1;
                    fuse_oc   <= 3'd0;
                    fuse_in_r <= {up_d, skip_x6_out};
                    fuse_sb_r <= skip_sb_out;
                    fuse_ox_r <= up_ox;
                    fuse_oy_r <= up_oy;
                end
            end

            // ---- Transfer Fuse -> Conf Head (back-to-back on head_ic==7 too) ----
            if ((!head_busy && fuse_done && (!out_v_r || m_ready)) ||
                (head_busy && head_ic == 3'd7 && (!out_v_r || m_ready) && fuse_done)) begin
                for (int c = 0; c < 8; c++) head_in_r[c] <= fuse_out_r[c];
                head_sb_r  <= fuse_done_sb;
                head_ox_r  <= fuse_done_ox;
                head_oy_r  <= fuse_done_oy;
                head_busy  <= 1'b1;
                head_ic    <= 3'd0;
                head_acc_r <= '0;
                fuse_done  <= 1'b0;
            end

            // ---- Output handshake ----
            if (out_v_r && m_ready) out_v_r <= 1'b0;

            // ---- Conf Head FSM + exp_p2_lut + exact d_out pass-through ----
            if (head_busy) begin
                if (head_ovf_c) overflow_sticky <= 1'b1;
                if (head_ic == 3'd7) begin
                    if (!out_v_r || m_ready) begin
                        head_ic   <= 3'd0;
                        out_v_r   <= 1'b1;
                        out_d_r   <= {sb_flags, sb_d_q, conf_out_c};
                        out_ox_r  <= head_ox_r;
                        out_oy_r  <= head_oy_r;
                        if (!fuse_done) begin
                            head_acc_r <= head_step_c;
                            head_busy  <= 1'b0;
                        end
                    end
                end else begin
                    head_acc_r <= head_step_c;
                    head_ic    <= head_ic + 3'd1;
                end
            end
        end
    end

endmodule
