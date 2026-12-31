// ============================================================================
// File        : bilinear_2x_up.sv
// Description : Multiplier-free exact 2x bilinear upsampler (align_corners=False)
//               matching fixed_point.py::_bilinear_2x_up_int() bit-for-bit!
//                 Weights strictly {9, 3, 3, 1} / 16 -> pure shift-add (0 DSPs!).
//               Reuses win3x3_dil_gen (DIL=1) + 1-row odd-row buffer to emit
//               exact raster order (0,0)..(W-1,H-1) with automatic odd H/W crop.
// ============================================================================

module bilinear_2x_up #(
    parameter int CH          = 16,
    parameter int DW          = 12,
    parameter int W_MAX       = 504,
    parameter int W2_MAX      = W_MAX / 2,
    parameter int EXTRA_BANKS = 1
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 s_clear,
    input  logic [15:0]          img_w,    // target FULL-RES W (even or odd)
    input  logic [15:0]          img_h,    // target FULL-RES H (even or odd)
    // Input lo-res stream (W2 x H2)
    input  logic                 s_valid,
    output logic                 s_ready,
    input  logic [CH*DW-1:0]     s_data,
    // Output hi-res stream in exact raster order (W x H)
    output logic                 m_valid,
    input  logic                 m_ready,
    output logic [CH*DW-1:0]     m_data,
    output logic [15:0]          m_ox,
    output logic [15:0]          m_oy,
    output logic                 m_eof
);

    localparam int BEAT_W = CH * DW;
    logic [15:0] w2, h2;
    assign w2 = (img_w + 16'd1) >> 1;
    assign h2 = (img_h + 16'd1) >> 1;

    logic                w_valid, w_ready;
    logic [9*BEAT_W-1:0] w_flat;
    logic [15:0]         w_lx, w_ly;
    logic                w_sof, w_eol, w_eof;

    win3x3_dil_gen #(
        .CH         (CH),
        .DW         (DW),
        .W_MAX      (W2_MAX),
        .DIL        (1),
        .EXTRA_BANKS(EXTRA_BANKS)
    ) u_win (
        .clk        (clk),
        .rst_n      (rst_n),
        .s_clear    (s_clear),
        .img_w      (w2),
        .img_h      (h2),
        .s_valid    (s_valid),
        .s_ready    (s_ready),
        .s_data     (s_data),
        .m_valid    (w_valid),
        .m_ready    (w_ready),
        .m_win_flat (w_flat),
        .m_ox       (w_lx),
        .m_oy       (w_ly),
        .m_sof      (w_sof),
        .m_eol      (w_eol),
        .m_eof      (w_eof)
    );

    // Exact shift-add {9,3,3,1}/16 (0 DSPs!)
    function automatic logic [BEAT_W-1:0] calc_quad(
        input logic [BEAT_W-1:0] a9,
        input logic [BEAT_W-1:0] b3,
        input logic [BEAT_W-1:0] c3,
        input logic [BEAT_W-1:0] d1
    );
        logic signed [DW-1:0] va, vb, vc, vd;
        logic signed [19:0]   s;
        logic signed [19:0]   r;
        begin
            for (int ch = 0; ch < CH; ch++) begin
                va = $signed(a9[ch*DW +: DW]);
                vb = $signed(b3[ch*DW +: DW]);
                vc = $signed(c3[ch*DW +: DW]);
                vd = $signed(d1[ch*DW +: DW]);
                s  = 20'(va) * 20'sd9 + 20'(vb) * 20'sd3 + 20'(vc) * 20'sd3 + 20'(vd);
                r  = (s + 20'sd8) >>> 4;
                if (r < 20'sd0)         calc_quad[ch*DW +: DW] = 12'd0;
                else if (r > 20'sd1536) calc_quad[ch*DW +: DW] = 12'd1536;
                else                    calc_quad[ch*DW +: DW] = r[DW-1:0];
            end
        end
    endfunction

    logic [BEAT_W-1:0] cmm, cm0, cmp, c0m, c00, c0p, cpm, cp0, cpp;
    logic [BEAT_W-1:0] q_tl, q_tr, q_bl, q_br;
    always_comb begin
        cmm = w_flat[0*BEAT_W +: BEAT_W];
        cm0 = w_flat[1*BEAT_W +: BEAT_W];
        cmp = w_flat[2*BEAT_W +: BEAT_W];
        c0m = w_flat[3*BEAT_W +: BEAT_W];
        c00 = w_flat[4*BEAT_W +: BEAT_W];
        c0p = w_flat[5*BEAT_W +: BEAT_W];
        cpm = w_flat[6*BEAT_W +: BEAT_W];
        cp0 = w_flat[7*BEAT_W +: BEAT_W];
        cpp = w_flat[8*BEAT_W +: BEAT_W];

        q_tl = calc_quad(c00, cm0, c0m, cmm);
        q_tr = calc_quad(c00, cm0, c0p, cmp);
        q_bl = calc_quad(c00, cp0, c0m, cpm);
        q_br = calc_quad(c00, cp0, c0p, cpp);
    end

    // 1-row odd-row buffer with explicit read-enable (100% stall-safe!)
    logic [BEAT_W-1:0] odd_row_mem [0:W_MAX-1];
    logic [BEAT_W-1:0] odd_rd_q;
    logic              odd_wr_en, odd_rd_en;
    logic [15:0]       odd_wr_addr, odd_rd_addr;
    logic [BEAT_W-1:0] odd_wr_data;

    always_ff @(posedge clk) begin
        if (odd_wr_en)
            odd_row_mem[odd_wr_addr] <= odd_wr_data;
        if (odd_rd_en)
            odd_rd_q <= odd_row_mem[odd_rd_addr];
    end

    typedef enum logic [2:0] {
        ST_EVEN_WAIT = 3'd0,  // emit (2lx, 2ly) & write q_bl
        ST_EVEN_R    = 3'd1,  // emit (2lx+1, 2ly) & write q_br
        ST_ODD_PRE   = 3'd2,  // issue read odd_row[0]
        ST_ODD_EMIT  = 3'd3   // emit odd row x=0..W-1 with backpressure safety
    } st_t;
    st_t st;

    logic [15:0]       cur_lx, cur_ly;
    logic [BEAT_W-1:0] hold_tr, hold_br;
    logic [15:0]       odd_emit_x;

    assign w_ready = (st == ST_EVEN_WAIT) && m_ready;

    always_comb begin
        odd_wr_en   = 1'b0;
        odd_wr_addr = 16'd0;
        odd_wr_data = '0;
        odd_rd_en   = 1'b0;
        odd_rd_addr = 16'd0;

        m_valid     = 1'b0;
        m_data      = '0;
        m_ox        = 16'd0;
        m_oy        = 16'd0;
        m_eof       = 1'b0;

        case (st)
            ST_EVEN_WAIT: begin
                if (w_valid) begin
                    m_valid = 1'b1;
                    m_data  = q_tl;
                    m_ox    = w_lx << 1;
                    m_oy    = w_ly << 1;
                    m_eof   = (m_ox == (img_w - 16'd1)) && (m_oy == (img_h - 16'd1));
                    if (m_ready) begin
                        odd_wr_en   = 1'b1;
                        odd_wr_addr = w_lx << 1;
                        odd_wr_data = q_bl;
                    end
                end
            end
            ST_EVEN_R: begin
                m_valid = 1'b1;
                m_data  = hold_tr;
                m_ox    = (cur_lx << 1) + 16'd1;
                m_oy    = cur_ly << 1;
                m_eof   = (m_ox == (img_w - 16'd1)) && (m_oy == (img_h - 16'd1));
                if (m_ready) begin
                    odd_wr_en   = 1'b1;
                    odd_wr_addr = (cur_lx << 1) + 16'd1;
                    odd_wr_data = hold_br;
                end
            end
            ST_ODD_PRE: begin
                // Read odd_row[0] cleanly into odd_rd_q
                odd_rd_en   = 1'b1;
                odd_rd_addr = 16'd0;
            end
            ST_ODD_EMIT: begin
                m_valid = 1'b1;
                m_data  = odd_rd_q;
                m_ox    = odd_emit_x;
                m_oy    = (cur_ly << 1) + 16'd1;
                m_eof   = (odd_emit_x == (img_w - 16'd1)) && (m_oy == (img_h - 16'd1));
                // Prefetch next element ONLY when current element is accepted!
                if (m_ready && ((odd_emit_x + 16'd1) < img_w)) begin
                    odd_rd_en   = 1'b1;
                    odd_rd_addr = odd_emit_x + 16'd1;
                end
            end
            default: ;
        endcase
    end

    // Wait: on ST_ODD_EMIT, prefetching (odd_emit_x + 1) on the cycle m_ready fires
    // updates odd_rd_q on the NEXT posedge (exact timing for odd_emit_x+1!).
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st         <= ST_EVEN_WAIT;
            cur_lx     <= '0;
            cur_ly     <= '0;
            hold_tr    <= '0;
            hold_br    <= '0;
            odd_emit_x <= '0;
        end else if (s_clear) begin
            st         <= ST_EVEN_WAIT;
            cur_lx     <= '0;
            cur_ly     <= '0;
            odd_emit_x <= '0;
        end else begin
            case (st)
                ST_EVEN_WAIT: begin
                    if (w_valid && m_ready) begin
                        cur_lx  <= w_lx;
                        cur_ly  <= w_ly;
                        hold_tr <= q_tr;
                        hold_br <= q_br;
                        if (((w_lx << 1) + 16'd1) < img_w) begin
                            st <= ST_EVEN_R;
                        end else if (((w_ly << 1) + 16'd1) < img_h) begin
                            st <= ST_ODD_PRE;
                        end else begin
                            st <= ST_EVEN_WAIT;
                        end
                    end
                end
                ST_EVEN_R: begin
                    if (m_ready) begin
                        if (cur_lx == (w2 - 16'd1)) begin
                            if (((cur_ly << 1) + 16'd1) < img_h)
                                st <= ST_ODD_PRE;
                            else
                                st <= ST_EVEN_WAIT;
                        end else begin
                            st <= ST_EVEN_WAIT;
                        end
                    end
                end
                ST_ODD_PRE: begin
                    odd_emit_x <= 16'd0;
                    st         <= ST_ODD_EMIT;
                end
                ST_ODD_EMIT: begin
                    if (m_ready) begin
                        if (odd_emit_x == (img_w - 16'd1))
                            st <= ST_EVEN_WAIT;
                        else
                            odd_emit_x <= odd_emit_x + 16'd1;
                    end
                end
                default: st <= ST_EVEN_WAIT;
            endcase
        end
    end

endmodule
