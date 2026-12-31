// ============================================================================
// File        : win3x3_dil_gen.sv
// Description : Generic replicate-padded 3x3 dilated window generator (DIL>=1)
//               supporting arbitrary even/odd W,H <= W_MAX, H_MAX and full
//               AXI-style valid/ready backpressure with zero border bugs.
//               Architecture:
//                 - NB = 2*DIL + 2 circular row BRAM banks (single-write,
//                   simultaneous top/mid/bot bank reads; zero R/W conflict!).
//                 - 3-cycle horizontal window fetcher (left, mid, right cols)
//                   => ZERO horizontal shift-register bloat even at DIL=6!
// ============================================================================

module win3x3_dil_gen #(
    parameter int CH          = 16,
    parameter int DW          = 12,
    parameter int W_MAX       = 252,
    parameter int DIL         = 1,
    parameter int EXTRA_BANKS = 1    // 1: NB=2*DIL+2 (bubble-free), 0: NB=2*DIL+1 (tighter BRAM)
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 s_clear,
    input  logic [15:0]          img_w,
    input  logic [15:0]          img_h,
    // Input raster stream
    input  logic                 s_valid,
    output logic                 s_ready,
    input  logic [CH*DW-1:0]     s_data,
    // Output 3x3 window stream: win_flat[(ky*3 + kx)*CH*DW +: CH*DW]
    output logic                 m_valid,
    input  logic                 m_ready,
    output logic [9*CH*DW-1:0]   m_win_flat,
    output logic [15:0]          m_ox,
    output logic [15:0]          m_oy,
    output logic                 m_sof,
    output logic                 m_eol,
    output logic                 m_eof
);

    localparam int BEAT_W = CH * DW;
    localparam int NB     = 2 * DIL + 1 + ((EXTRA_BANKS != 0) ? 1 : 0);
    localparam int AW     = (W_MAX <= 1) ? 1 : $clog2(W_MAX);
    localparam int BW     = (NB <= 1) ? 1 : $clog2(NB);

    // ------------------------------------------------------------------------
    // Circular row banks (1 bank per slot; synthesizes to clean BRAMs)
    // Using flattened 2D array indexed by {bank, col} for clean ModelSim/synth
    // ------------------------------------------------------------------------
    // Note: Keep separate per-bank RAMs via generate so Quartus/Vivado infer
    // independent dual-port M10K/M20K/BRAM blocks with zero mux conflict!
    logic [BEAT_W-1:0] wr_data_g;
    logic              wr_en_bank [0:NB-1];
    logic [AW-1:0]     wr_col_g;
    logic [AW-1:0]     rd_col_g;
    logic [BEAT_W-1:0] rd_q_bank  [0:NB-1];

    genvar gi;
    generate
        for (gi = 0; gi < NB; gi++) begin : gen_bank
            logic [BEAT_W-1:0] mem [0:W_MAX-1];
            always_ff @(posedge clk) begin
                if (wr_en_bank[gi])
                    mem[wr_col_g] <= wr_data_g;
                rd_q_bank[gi] <= mem[rd_col_g];
            end
        end
    endgenerate

    // Helper: increment slot mod NB (no % operator!)
    function automatic logic [BW-1:0] inc_slot(input logic [BW-1:0] s);
        if (int'(s) == (NB - 1)) inc_slot = '0;
        else                     inc_slot = s + 1'b1;
    endfunction

    // Track exact modulo-NB slots directly as registers (ZERO % dividers in RTL!)
    logic [15:0]   in_x, in_y;
    logic [BW-1:0] in_slot;
    logic          in_frame_done;
    logic [15:0]   rows_written;      // number of COMPLETE input rows written (0..img_h)

    logic [15:0]   out_x, out_y;
    logic [BW-1:0] top_slot, mid_slot, bot_slot;
    logic [15:0]   top_y_r, bot_y_r;
    logic          out_frame_done;

    // Input acceptance: stall only if writing next row would overwrite top_y_r
    // (guaranteed space when in_y < top_y_r + NB) or frame already received.
    logic in_can_write;
    logic in_fire;
    assign in_can_write = (!in_frame_done) && (in_y < (top_y_r + 16'(NB)));
    assign s_ready      = in_can_write;
    assign in_fire      = s_valid && s_ready;

    assign wr_data_g = s_data;
    assign wr_col_g  = in_x[AW-1:0];

    always_comb begin
        for (int b = 0; b < NB; b++) begin
            wr_en_bank[b] = in_fire && (int'(in_slot) == b);
        end
    end

    // ------------------------------------------------------------------------
    // 3-cycle horizontal window fetcher per output pixel:
    //   phase 0: issue read for left_x   (latches into reg on next clk)
    //   phase 1: issue read for mid_x,   capture left_x
    //   phase 2: issue read for right_x, capture mid_x
    //   phase 3: capture right_x -> present m_valid!
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_IDLE    = 3'd0,
        ST_RD_MID  = 3'd1,
        ST_RD_RGT  = 3'd2,
        ST_CAP_RGT = 3'd3,
        ST_HOLD    = 3'd4
    } st_t;

    st_t st;
    logic [BW-1:0] cap_top_slot, cap_mid_slot, cap_bot_slot;
    logic [15:0]   left_x_c, mid_x_c, right_x_c;
    logic [15:0]   bot_need_y;
    logic          can_start_out;

    always_comb begin
        bot_need_y = ((out_y + 16'(DIL)) >= img_h) ? (img_h - 16'd1) : (out_y + 16'(DIL));
        can_start_out = (!out_frame_done) && (rows_written > bot_need_y);

        left_x_c  = (out_x < 16'(DIL)) ? 16'd0 : (out_x - 16'(DIL));
        mid_x_c   = out_x;
        right_x_c = ((out_x + 16'(DIL)) >= img_w) ? (img_w - 16'd1) : (out_x + 16'(DIL));

        case (st)
            ST_IDLE:    rd_col_g = left_x_c[AW-1:0];
            ST_RD_MID:  rd_col_g = mid_x_c[AW-1:0];
            ST_RD_RGT:  rd_col_g = right_x_c[AW-1:0];
            default:    rd_col_g = mid_x_c[AW-1:0];
        endcase
    end

    // Window output registers: 3 rows x 3 cols
    logic [BEAT_W-1:0] w00, w01, w02;
    logic [BEAT_W-1:0] w10, w11, w12;
    logic [BEAT_W-1:0] w20, w21, w22;

    assign m_valid    = (st == ST_HOLD);
    assign m_ox       = out_x;
    assign m_oy       = out_y;
    assign m_sof      = (st == ST_HOLD) && (out_x == 16'd0) && (out_y == 16'd0);
    assign m_eol      = (st == ST_HOLD) && (out_x == (img_w - 16'd1));
    assign m_eof      = (st == ST_HOLD) && (out_x == (img_w - 16'd1)) && (out_y == (img_h - 16'd1));
    assign m_win_flat = {w22, w21, w20, w12, w11, w10, w02, w01, w00};

    // Bank read muxes
    logic [BEAT_W-1:0] rd_top_d, rd_mid_d, rd_bot_d;
    always_comb begin
        rd_top_d = rd_q_bank[cap_top_slot];
        rd_mid_d = rd_q_bank[cap_mid_slot];
        rd_bot_d = rd_q_bank[cap_bot_slot];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_x           <= '0;
            in_y           <= '0;
            in_slot        <= '0;
            in_frame_done  <= 1'b0;
            rows_written   <= '0;
            out_x          <= '0;
            out_y          <= '0;
            top_slot       <= '0;
            mid_slot       <= '0;
            bot_slot       <= '0;
            top_y_r        <= '0;
            bot_y_r        <= '0;
            out_frame_done <= 1'b0;
            cap_top_slot   <= '0;
            cap_mid_slot   <= '0;
            cap_bot_slot   <= '0;
            st             <= ST_IDLE;
            w00 <= '0; w01 <= '0; w02 <= '0;
            w10 <= '0; w11 <= '0; w12 <= '0;
            w20 <= '0; w21 <= '0; w22 <= '0;
        end else if (s_clear) begin
            in_x           <= '0;
            in_y           <= '0;
            in_slot        <= '0;
            in_frame_done  <= 1'b0;
            rows_written   <= '0;
            out_x          <= '0;
            out_y          <= '0;
            top_slot       <= '0;
            mid_slot       <= '0;
            bot_slot       <= '0;
            top_y_r        <= '0;
            bot_y_r        <= '0;
            out_frame_done <= 1'b0;
            st             <= ST_IDLE;
        end else begin
            // ---- Write side (tracks completed rows & modulo-NB slot) ----
            if (in_fire) begin
                // Initialize bot_slot cleanly when row bot_need_y=min(DIL,H-1) finishes
                if (in_x == (img_w - 16'd1)) begin
                    in_x         <= '0;
                    rows_written <= rows_written + 16'd1;
                    // Track initial bot_slot for out_y=0 as rows arrive
                    if (out_y == 16'd0 && in_y <= 16'(DIL)) begin
                        bot_slot <= in_slot;
                        bot_y_r  <= in_y;
                    end
                    if (in_y == (img_h - 16'd1)) begin
                        in_y          <= '0;
                        in_slot       <= '0;
                        in_frame_done <= 1'b1;
                    end else begin
                        in_y    <= in_y + 16'd1;
                        in_slot <= inc_slot(in_slot);
                    end
                end else begin
                    in_x <= in_x + 16'd1;
                end
            end

            // ---- Read side (3-cycle horizontal window fetcher) ----
            case (st)
                ST_IDLE: begin
                    if (can_start_out) begin
                        cap_top_slot <= top_slot;
                        cap_mid_slot <= mid_slot;
                        cap_bot_slot <= bot_slot;
                        st           <= ST_RD_MID;
                    end
                end
                ST_RD_MID: begin
                    // rd_q_bank now holds left_x! rd_col_g currently requests mid_x.
                    w00 <= rd_top_d;
                    w10 <= rd_mid_d;
                    w20 <= rd_bot_d;
                    st  <= ST_RD_RGT;
                end
                ST_RD_RGT: begin
                    // rd_q_bank now holds mid_x! rd_col_g currently requests right_x.
                    w01 <= rd_top_d;
                    w11 <= rd_mid_d;
                    w21 <= rd_bot_d;
                    st  <= ST_CAP_RGT;
                end
                ST_CAP_RGT: begin
                    // rd_q_bank now holds right_x!
                    w02 <= rd_top_d;
                    w12 <= rd_mid_d;
                    w22 <= rd_bot_d;
                    st  <= ST_HOLD;
                end
                ST_HOLD: begin
                    if (m_ready) begin
                        if (out_x == (img_w - 16'd1)) begin
                            out_x <= '0;
                            if (out_y == (img_h - 16'd1)) begin
                                // Auto-reset for next frame cleanly!
                                out_y          <= '0;
                                top_slot       <= '0;
                                mid_slot       <= '0;
                                bot_slot       <= '0;
                                top_y_r        <= '0;
                                bot_y_r        <= '0;
                                rows_written   <= '0;
                                in_frame_done  <= 1'b0;
                                out_frame_done <= 1'b0;
                            end else begin
                                logic [15:0] next_oy;
                                next_oy = out_y + 16'd1;
                                out_y    <= next_oy;
                                mid_slot <= inc_slot(mid_slot);
                                // Advance top_slot only once out_y >= DIL (replicate top border)
                                if (next_oy > 16'(DIL)) begin
                                    top_slot <= inc_slot(top_slot);
                                    top_y_r  <= top_y_r + 16'd1;
                                end
                                // Advance bot_slot only while out_y + DIL < H (replicate bot border)
                                if ((next_oy + 16'(DIL)) < img_h) begin
                                    bot_slot <= inc_slot(bot_slot);
                                    bot_y_r  <= bot_y_r + 16'd1;
                                end
                            end
                        end else begin
                            out_x <= out_x + 16'd1;
                        end
                        st <= ST_IDLE;
                    end
                end
                default: st <= ST_IDLE;
            endcase
        end
    end

endmodule
