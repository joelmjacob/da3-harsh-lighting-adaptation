// ============================================================================
// File        : glare_shadow_conf_calib_top.sv
// Project     : DA3 Harsh-Lighting Confidence Calibration Hardware IP
// Description : Vendor-agnostic, streaming 3-mode FPGA IP core:
//                 Mode 0 (Bypass + Flags) : 1-row cue/edge latency, II=1 (1 px/clk)
//                 Mode 1 (Analytic Opt 4) : 1-row+1-clk latency, II=1, CSR gains
//                 Mode 2 (Track A-2 CNN)  : W8A12_Q4.8 DW-sep dilated CNN, II=8,
//                                           0 DDR frame barriers, runtime-loadable
//                                           weights/biases via AXI4-Lite CSRs.
//               Guarantees:
//                 - Exact depth wire pass-through (d_out == d_in, 0.00% drift)
//                 - Bit-exact match (0-LSB error!) vs hw_golden/vectors/
//                 - Full AXI4-Stream backpressure + AXI4-Lite CSR compliance
//                 - Dynamic power saving: CNN input gated when Mode != 2
// ============================================================================

module glare_shadow_conf_calib_top #(
    parameter int H_MAX              = 504,
    parameter int W_MAX              = 504,
    parameter int SKIP_ROWS_CAP      = 42,
    parameter int EXTRA_BANKS        = 1,
    parameter int INCLUDE_DEPTH_FIFO = 1,
    parameter string W_MEM_DIR       = "../hw_golden/weights_mem",
    parameter string LUT_MEM_DIR     = "../hw_golden/luts_mem"
) (
    input  logic        clk,
    input  logic        rst_n,

    // AXI4-Lite Control/Status Register Interface
    input  logic [7:0]  s_axil_awaddr,
    input  logic        s_axil_awvalid,
    output logic        s_axil_awready,
    input  logic [31:0] s_axil_wdata,
    input  logic [3:0]  s_axil_wstrb,
    input  logic        s_axil_wvalid,
    output logic        s_axil_wready,
    output logic [1:0]  s_axil_bresp,
    output logic        s_axil_bvalid,
    input  logic        s_axil_bready,
    input  logic [7:0]  s_axil_araddr,
    input  logic        s_axil_arvalid,
    output logic        s_axil_arready,
    output logic [31:0] s_axil_rdata,
    output logic [1:0]  s_axil_rresp,
    output logic        s_axil_rvalid,
    input  logic        s_axil_rready,

    // AXI4-Stream Slave Input: {8'b0, R[7:0], G[7:0], B[7:0], d_q[15:0], c_q[15:0]}
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic [55:0] s_axis_tdata,
    input  logic        s_axis_tlast,
    input  logic        s_axis_tuser, // SOF

    // AXI4-Stream Master Output: {flags[3:0], d_out[15:0], c_out[15:0]}
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic [35:0] m_axis_tdata,
    output logic        m_axis_tlast,
    output logic        m_axis_tuser  // SOF
);

    import gs_calib_pkg::*;

    // ------------------------------------------------------------------------
    // 1. AXI4-Lite CSRs
    // ------------------------------------------------------------------------
    logic        ctrl_en, ctrl_use_ext_ref, soft_reset_pulse;
    logic [1:0]  ctrl_mode;
    logic [15:0] img_w, img_h;
    logic [7:0]  glare_thresh_u8, shadow_thresh_u8, edge_thresh_u8;
    logic [8:0]  b_sh_q8, b_gl_q8, min_mult_q8;
    logic signed [15:0] ref_log_d_ext_q8;

    logic        stat_busy, stat_frame_done_pulse, stat_overflow_sticky, stat_ref_valid;
    logic signed [15:0] stat_ref_log_d_obs_q8;

    logic        w_wr_en;
    logic [11:0] w_wr_addr;
    logic [31:0] w_wr_data;

    axi_lite_csr u_csr (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .s_axil_awaddr         (s_axil_awaddr),
        .s_axil_awvalid        (s_axil_awvalid),
        .s_axil_awready        (s_axil_awready),
        .s_axil_wdata          (s_axil_wdata),
        .s_axil_wstrb          (s_axil_wstrb),
        .s_axil_wvalid         (s_axil_wvalid),
        .s_axil_wready         (s_axil_wready),
        .s_axil_bresp          (s_axil_bresp),
        .s_axil_bvalid         (s_axil_bvalid),
        .s_axil_bready         (s_axil_bready),
        .s_axil_araddr         (s_axil_araddr),
        .s_axil_arvalid        (s_axil_arvalid),
        .s_axil_arready        (s_axil_arready),
        .s_axil_rdata          (s_axil_rdata),
        .s_axil_rresp          (s_axil_rresp),
        .s_axil_rvalid         (s_axil_rvalid),
        .s_axil_rready         (s_axil_rready),
        .ctrl_en               (ctrl_en),
        .ctrl_mode             (ctrl_mode),
        .ctrl_use_ext_ref      (ctrl_use_ext_ref),
        .soft_reset_pulse      (soft_reset_pulse),
        .img_w                 (img_w),
        .img_h                 (img_h),
        .glare_thresh_u8       (glare_thresh_u8),
        .shadow_thresh_u8      (shadow_thresh_u8),
        .edge_thresh_u8        (edge_thresh_u8),
        .b_sh_q8               (b_sh_q8),
        .b_gl_q8               (b_gl_q8),
        .min_mult_q8           (min_mult_q8),
        .ref_log_d_ext_q8      (ref_log_d_ext_q8),
        .stat_busy             (stat_busy),
        .stat_frame_done_pulse (stat_frame_done_pulse),
        .stat_overflow_sticky  (stat_overflow_sticky),
        .stat_ref_valid        (stat_ref_valid),
        .stat_ref_log_d_obs_q8 (stat_ref_log_d_obs_q8),
        .w_wr_en               (w_wr_en),
        .w_wr_addr             (w_wr_addr),
        .w_wr_data             (w_wr_data)
    );

    // ------------------------------------------------------------------------
    // 2. Shared Cue Extractor + Hazard Flag Generator (all 3 modes!)
    // ------------------------------------------------------------------------
    logic        cue_s_valid, cue_s_ready;
    logic        cue_m_valid, cue_m_ready;
    logic [15:0] cue_ox, cue_oy;
    logic [8:0]  cue_y_q8, cue_gl_q8, cue_sh_q8;
    logic [7:0]  cue_gr_q8;
    logic [15:0] cue_d_q, cue_c_q;
    logic [3:0]  cue_flags;
    logic        cue_sof, cue_eol, cue_eof;

    assign cue_s_valid   = s_axis_tvalid && ctrl_en;
    assign s_axis_tready = ctrl_en ? cue_s_ready : 1'b0;

    cue_extract #(
        .W_MAX    (W_MAX),
        .SQRT_FILE({LUT_MEM_DIR, "/sqrt_lut.mem"})
    ) u_cue (
        .clk              (clk),
        .rst_n            (rst_n),
        .s_clear          (soft_reset_pulse),
        .img_w            (img_w),
        .img_h            (img_h),
        .glare_thresh_u8  (glare_thresh_u8),
        .shadow_thresh_u8 (shadow_thresh_u8),
        .edge_thresh_u8   (edge_thresh_u8),
        .s_valid          (cue_s_valid),
        .s_ready          (cue_s_ready),
        .s_r              (s_axis_tdata[55:48]),
        .s_g              (s_axis_tdata[47:40]),
        .s_b              (s_axis_tdata[39:32]),
        .s_d_q            (s_axis_tdata[31:16]),
        .s_c_q            (s_axis_tdata[15:0]),
        .m_valid          (cue_m_valid),
        .m_ready          (cue_m_ready),
        .m_ox             (cue_ox),
        .m_oy             (cue_oy),
        .m_y_q8           (cue_y_q8),
        .m_gl_q8          (cue_gl_q8),
        .m_sh_q8          (cue_sh_q8),
        .m_gr_q8          (cue_gr_q8),
        .m_d_q            (cue_d_q),
        .m_c_q            (cue_c_q),
        .m_flags          (cue_flags),
        .m_sof            (cue_sof),
        .m_eol            (cue_eol),
        .m_eof            (cue_eof)
    );

    // ------------------------------------------------------------------------
    // 3. Shared Log-LUTs (ln_d, log1p_c) + hist64 Median (tracks every frame!)
    // ------------------------------------------------------------------------
    logic signed [15:0] ln_d_q8;
    logic signed [15:0] ln_c1_q8;

    // Dynamic power CE gating: freeze log1p(c) & x6 CNN inputs when mode != CNN
    logic mode_is_cnn;
    assign mode_is_cnn = (ctrl_mode == MODE_CNN);

    ln_clz_lut #(.X_W(16), .X_FB(9), .OUT_W(16), .LUT_FILE({LUT_MEM_DIR, "/ln_m_lut.mem"})) u_ln_d (
        .x_uint (cue_d_q),
        .ln_q8  (ln_d_q8)
    );

    ln_clz_lut #(.X_W(17), .X_FB(10), .OUT_W(16), .LUT_FILE({LUT_MEM_DIR, "/ln_m_lut.mem"})) u_ln_c (
        .x_uint (mode_is_cnn ? ({1'b0, cue_c_q} + 17'd1024) : 17'd1024),
        .ln_q8  (ln_c1_q8)
    );

    logic               hist_ref_valid, hist_scanning;
    logic signed [15:0] hist_ref_q8;
    logic               cue_fire;
    assign cue_fire = cue_m_valid && cue_m_ready;

    hist64_median u_hist (
        .clk          (clk),
        .rst_n        (rst_n),
        .s_clear      (soft_reset_pulse),
        .pix_valid    (cue_fire),
        .ln_d_q8      (ln_d_q8),
        .frame_eof    (cue_fire && cue_eof),
        .ref_valid    (hist_ref_valid),
        .ref_log_d_q8 (hist_ref_q8),
        .scanning     (hist_scanning)
    );

    assign stat_ref_valid        = hist_ref_valid;
    assign stat_ref_log_d_obs_q8 = hist_ref_q8;

    // Choose ref_log_d: external CSR override (still-image bit-exact) or streaming previous-frame median
    logic signed [15:0] active_ref_q8;
    assign active_ref_q8 = (ctrl_use_ext_ref || !hist_ref_valid) ? ref_log_d_ext_q8 : hist_ref_q8;

    // Build 6-channel INT12 Q4.8 vector: [x0(log_d_rel), x1(log1p_c), Y, glare, shadow, grad]
    logic signed [15:0] x0_raw_q8;
    logic signed [11:0] x0_q8, x1_q8;
    logic [71:0]        x6_bus;
    logic [35:0]        sb_bus;

    always_comb begin
        x0_raw_q8 = ln_d_q8 - active_ref_q8;
        if (x0_raw_q8 < -16'sd1280)     x0_q8 = X0_LO;
        else if (x0_raw_q8 > 16'sd1280) x0_q8 = X0_HI;
        else                            x0_q8 = x0_raw_q8[11:0];

        if (ln_c1_q8 < 16'sd0)          x1_q8 = 12'sd0;
        else if (ln_c1_q8 > 16'sd2047)  x1_q8 = ACT_HI;
        else                            x1_q8 = ln_c1_q8[11:0];

        x6_bus = {
            4'b0, cue_gr_q8,           // ch5: grad   (0..255)
            3'b0, cue_sh_q8,           // ch4: shadow (0..256)
            3'b0, cue_gl_q8,           // ch3: glare  (0..256)
            3'b0, cue_y_q8,            // ch2: Y      (0..255)
            x1_q8,                     // ch1: log1p(c)
            x0_q8                      // ch0: log_d - ref_log_d
        };
        sb_bus = {cue_flags, cue_d_q, cue_c_q};
    end

    // ------------------------------------------------------------------------
    // 4. Mode 1 Fast Path (II=1, zero CNN switching!)
    // ------------------------------------------------------------------------
    logic        m1_in_v, m1_in_r, m1_out_v, m1_out_r;
    logic [15:0] m1_d_q, m1_c_q;
    logic [3:0]  m1_flags;
    logic        m1_sof, m1_eol;

    assign m1_in_v  = cue_m_valid && (ctrl_mode == MODE_ANALYTIC);
    assign m1_out_r = m_axis_tready && (ctrl_mode == MODE_ANALYTIC);

    analytic_mode1 u_mode1 (
        .clk         (clk),
        .rst_n       (rst_n),
        .s_clear     (soft_reset_pulse),
        .b_sh_q8     (b_sh_q8),
        .b_gl_q8     (b_gl_q8),
        .min_mult_q8 (min_mult_q8),
        .in_valid    (m1_in_v),
        .in_ready    (m1_in_r),
        .in_gl_q8    (cue_gl_q8),
        .in_sh_q8    (cue_sh_q8),
        .in_d_q      (cue_d_q),
        .in_c_q      (cue_c_q),
        .in_flags    (cue_flags),
        .in_sof      (cue_sof),
        .in_eol      (cue_eol),
        .out_valid   (m1_out_v),
        .out_ready   (m1_out_r),
        .out_d_q     (m1_d_q),
        .out_c_q     (m1_c_q),
        .out_flags   (m1_flags),
        .out_sof     (m1_sof),
        .out_eol     (m1_eol)
    );

    // ------------------------------------------------------------------------
    // 5. Mode 2 CNN Streaming Engine (II=8, input-gated in Modes 0 & 1!)
    // ------------------------------------------------------------------------
    logic        cnn_in_v, cnn_in_r, cnn_out_v, cnn_out_r;
    logic [35:0] cnn_out_d;
    logic        cnn_sof, cnn_eol, cnn_eof;

    assign cnn_in_v  = cue_m_valid && (ctrl_mode == MODE_CNN);
    assign cnn_out_r = m_axis_tready && (ctrl_mode == MODE_CNN);

    cnn_engine_ii8 #(
        .H_MAX             (H_MAX),
        .W_MAX             (W_MAX),
        .SKIP_ROWS_CAP     (SKIP_ROWS_CAP),
        .EXTRA_BANKS       (EXTRA_BANKS),
        .INCLUDE_DEPTH_FIFO(INCLUDE_DEPTH_FIFO),
        .W_MEM_DIR         (W_MEM_DIR),
        .EXP_FILE          ({LUT_MEM_DIR, "/exp_p2_lut.mem"})
    ) u_cnn (
        .clk             (clk),
        .rst_n           (rst_n),
        .s_clear         (soft_reset_pulse),
        .img_w           (img_w),
        .img_h           (img_h),
        .w_wr_en         (w_wr_en),
        .w_wr_addr       (w_wr_addr),
        .w_wr_data       (w_wr_data),
        .s_valid         (cnn_in_v),
        .s_ready         (cnn_in_r),
        .s_x6            (mode_is_cnn ? x6_bus : 72'd0),
        .s_sideband      (mode_is_cnn ? sb_bus : 36'd0),
        .m_valid         (cnn_out_v),
        .m_ready         (cnn_out_r),
        .m_data          (cnn_out_d),
        .m_sof           (cnn_sof),
        .m_eol           (cnn_eol),
        .m_eof           (cnn_eof),
        .overflow_sticky (stat_overflow_sticky)
    );

    // ------------------------------------------------------------------------
    // 6. Output Mode Mux (Mode 0 direct, Mode 1 analytic, Mode 2 CNN)
    // ------------------------------------------------------------------------
    always_comb begin
        case (ctrl_mode)
            MODE_BYPASS: begin
                cue_m_ready   = m_axis_tready;
                m_axis_tvalid = cue_m_valid;
                m_axis_tdata  = {cue_flags, cue_d_q, cue_c_q};
                m_axis_tlast  = cue_eol;
                m_axis_tuser  = cue_sof;
            end
            MODE_ANALYTIC: begin
                cue_m_ready   = m1_in_r;
                m_axis_tvalid = m1_out_v;
                m_axis_tdata  = {m1_flags, m1_d_q, m1_c_q};
                m_axis_tlast  = m1_eol;
                m_axis_tuser  = m1_sof;
            end
            default: begin // MODE_CNN
                cue_m_ready   = cnn_in_r;
                m_axis_tvalid = cnn_out_v;
                m_axis_tdata  = cnn_out_d;
                m_axis_tlast  = cnn_eol;
                m_axis_tuser  = cnn_sof;
            end
        endcase
    end

    // Track busy & frame_done status cleanly
    logic [19:0] out_pix_cnt, frame_total_px;
    logic        frame_active;
    assign frame_total_px = 20'(img_w) * 20'(img_h);
    assign stat_busy      = frame_active || hist_scanning;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            frame_active          <= 1'b0;
            out_pix_cnt           <= '0;
            stat_frame_done_pulse <= 1'b0;
        end else if (soft_reset_pulse) begin
            frame_active          <= 1'b0;
            out_pix_cnt           <= '0;
            stat_frame_done_pulse <= 1'b0;
        end else begin
            stat_frame_done_pulse <= 1'b0;
            if (s_axis_tvalid && s_axis_tready && s_axis_tuser)
                frame_active <= 1'b1;

            if (m_axis_tvalid && m_axis_tready) begin
                if (out_pix_cnt == (frame_total_px - 20'd1)) begin
                    out_pix_cnt           <= '0;
                    frame_active          <= 1'b0;
                    stat_frame_done_pulse <= 1'b1;
                end else begin
                    out_pix_cnt <= out_pix_cnt + 20'd1;
                end
            end
        end
    end

    logic _unused_ok;
    assign _unused_ok = &{1'b0, s_axis_tlast, cue_ox, cue_oy, cnn_eof};

endmodule
