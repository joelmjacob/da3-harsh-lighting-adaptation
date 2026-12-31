// ============================================================================
// File        : axi_lite_csr.sv
// Description : AXI4-Lite slave control/status register block matching exact
//               CSR map in hw_golden/config.json (0x00..0x20), with runtime
//               auto-increment weight/bias loader port.
// ============================================================================

module axi_lite_csr (
    input  logic        clk,
    input  logic        rst_n,
    // AXI4-Lite Slave Interface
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
    // Configuration outputs
    output logic        ctrl_en,
    output logic [1:0]  ctrl_mode,
    output logic        ctrl_use_ext_ref,
    output logic        soft_reset_pulse,
    output logic [15:0] img_w,
    output logic [15:0] img_h,
    output logic [7:0]  glare_thresh_u8,
    output logic [7:0]  shadow_thresh_u8,
    output logic [7:0]  edge_thresh_u8,
    output logic [8:0]  b_sh_q8,
    output logic [8:0]  b_gl_q8,
    output logic [8:0]  min_mult_q8,
    output logic signed [15:0] ref_log_d_ext_q8,
    // Status inputs
    input  logic        stat_busy,
    input  logic        stat_frame_done_pulse,
    input  logic        stat_overflow_sticky,
    input  logic        stat_ref_valid,
    input  logic signed [15:0] stat_ref_log_d_obs_q8,
    // Runtime weight/bias loader write port
    output logic        w_wr_en,
    output logic [11:0] w_wr_addr,
    output logic [31:0] w_wr_data
);

    import gs_calib_pkg::*;

    logic [31:0] r_ctrl;
    logic        r_frame_done_sticky;
    logic [31:0] r_frame_dim;
    logic [31:0] r_cue_thresh;
    logic [31:0] r_analytic_gain;
    logic [15:0] r_ref_ext;
    logic [11:0] r_w_addr;

    assign ctrl_en          = r_ctrl[0];
    assign ctrl_mode        = r_ctrl[2:1];
    assign ctrl_use_ext_ref = r_ctrl[3];
    assign img_w            = r_frame_dim[15:0];
    assign img_h            = r_frame_dim[31:16];
    assign glare_thresh_u8  = r_cue_thresh[7:0];
    assign shadow_thresh_u8 = r_cue_thresh[15:8];
    assign edge_thresh_u8   = r_cue_thresh[23:16];
    assign b_sh_q8          = r_analytic_gain[8:0];
    assign b_gl_q8          = r_analytic_gain[17:9];
    assign min_mult_q8      = r_analytic_gain[26:18];
    assign ref_log_d_ext_q8 = $signed(r_ref_ext);

    // Simple single-beat AXI4-Lite handshake (accept AW+W together)
    logic wr_go;
    assign wr_go          = s_axil_awvalid && s_axil_wvalid && (!s_axil_bvalid);
    assign s_axil_awready = wr_go;
    assign s_axil_wready  = wr_go;
    assign s_axil_bresp   = 2'b00; // OKAY

    logic rd_go;
    assign rd_go          = s_axil_arvalid && (!s_axil_rvalid);
    assign s_axil_arready = rd_go;
    assign s_axil_rresp   = 2'b00; // OKAY

    // Write logic
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_ctrl              <= 32'h0000_0005; // en=1, mode=2 (CNN), use_ext=0
            r_frame_done_sticky <= 1'b0;
            r_frame_dim         <= {16'd280, 16'd504};
            r_cue_thresh        <= {8'd0, EDGE_THRESH_DEF, SHADOW_THRESH_DEF, GLARE_THRESH_DEF};
            r_analytic_gain     <= {5'd0, MIN_MULT_Q8_DEF, B_GL_Q8_DEF, B_SH_Q8_DEF};
            r_ref_ext           <= 16'd0;
            r_w_addr            <= 12'd0;
            soft_reset_pulse    <= 1'b0;
            w_wr_en             <= 1'b0;
            w_wr_addr           <= 12'd0;
            w_wr_data           <= 32'd0;
            s_axil_bvalid       <= 1'b0;
        end else begin
            soft_reset_pulse <= 1'b0;
            w_wr_en          <= 1'b0;

            if (stat_frame_done_pulse)
                r_frame_done_sticky <= 1'b1;

            if (s_axil_bvalid && s_axil_bready)
                s_axil_bvalid <= 1'b0;

            if (wr_go) begin
                s_axil_bvalid <= 1'b1;
                case (s_axil_awaddr)
                    CSR_CTRL: begin
                        if (s_axil_wstrb[0]) begin
                            r_ctrl[3:0]      <= s_axil_wdata[3:0];
                            soft_reset_pulse <= s_axil_wdata[4];
                            if (s_axil_wdata[4]) r_frame_done_sticky <= 1'b0;
                        end
                    end
                    CSR_STATUS: begin
                        // W1C on frame_done sticky [1]
                        if (s_axil_wstrb[0] && s_axil_wdata[1])
                            r_frame_done_sticky <= 1'b0;
                    end
                    CSR_FRAME_DIM: begin
                        if (s_axil_wstrb[0]) r_frame_dim[7:0]   <= s_axil_wdata[7:0];
                        if (s_axil_wstrb[1]) r_frame_dim[15:8]  <= s_axil_wdata[15:8];
                        if (s_axil_wstrb[2]) r_frame_dim[23:16] <= s_axil_wdata[23:16];
                        if (s_axil_wstrb[3]) r_frame_dim[31:24] <= s_axil_wdata[31:24];
                    end
                    CSR_CUE_THRESH: begin
                        if (s_axil_wstrb[0]) r_cue_thresh[7:0]   <= s_axil_wdata[7:0];
                        if (s_axil_wstrb[1]) r_cue_thresh[15:8]  <= s_axil_wdata[15:8];
                        if (s_axil_wstrb[2]) r_cue_thresh[23:16] <= s_axil_wdata[23:16];
                    end
                    CSR_ANALYTIC_GAIN: begin
                        if (s_axil_wstrb[0]) r_analytic_gain[7:0]   <= s_axil_wdata[7:0];
                        if (s_axil_wstrb[1]) r_analytic_gain[15:8]  <= s_axil_wdata[15:8];
                        if (s_axil_wstrb[2]) r_analytic_gain[23:16] <= s_axil_wdata[23:16];
                        if (s_axil_wstrb[3]) r_analytic_gain[31:24] <= s_axil_wdata[31:24];
                    end
                    CSR_REF_LOG_D_EXT: begin
                        if (s_axil_wstrb[0]) r_ref_ext[7:0]  <= s_axil_wdata[7:0];
                        if (s_axil_wstrb[1]) r_ref_ext[15:8] <= s_axil_wdata[15:8];
                    end
                    CSR_W_LOAD_ADDR: begin
                        if (s_axil_wstrb[0]) r_w_addr[7:0]  <= s_axil_wdata[7:0];
                        if (s_axil_wstrb[1]) r_w_addr[11:8] <= s_axil_wdata[11:8];
                    end
                    CSR_W_LOAD_DATA: begin
                        w_wr_en   <= 1'b1;
                        w_wr_addr <= r_w_addr;
                        w_wr_data <= s_axil_wdata;
                        r_w_addr  <= r_w_addr + 12'd1; // auto-increment
                    end
                    default: ;
                endcase
            end
        end
    end

    // Read logic
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axil_rvalid <= 1'b0;
            s_axil_rdata  <= 32'd0;
        end else begin
            if (s_axil_rvalid && s_axil_rready)
                s_axil_rvalid <= 1'b0;

            if (rd_go) begin
                s_axil_rvalid <= 1'b1;
                case (s_axil_araddr)
                    CSR_CTRL:          s_axil_rdata <= r_ctrl;
                    CSR_STATUS:        s_axil_rdata <= {28'd0, stat_ref_valid, stat_overflow_sticky, r_frame_done_sticky, stat_busy};
                    CSR_FRAME_DIM:     s_axil_rdata <= r_frame_dim;
                    CSR_CUE_THRESH:    s_axil_rdata <= r_cue_thresh;
                    CSR_ANALYTIC_GAIN: s_axil_rdata <= r_analytic_gain;
                    CSR_REF_LOG_D_EXT: s_axil_rdata <= {{16{r_ref_ext[15]}}, r_ref_ext};
                    CSR_REF_LOG_D_OBS: s_axil_rdata <= {{16{stat_ref_log_d_obs_q8[15]}}, stat_ref_log_d_obs_q8};
                    CSR_W_LOAD_ADDR:   s_axil_rdata <= {20'd0, r_w_addr};
                    default:           s_axil_rdata <= 32'd0;
                endcase
            end
        end
    end

endmodule
