// ============================================================================
// File        : win2x2_s2_gen.sv
// Description : Replicate-padded 2x2 stride-2 window generator supporting
//               arbitrary even or odd H, W <= H_MAX, W_MAX.
//               Matches F.pad(x, (0, W&1, 0, H&1), 'replicate') + 2x2 s=2 conv
//               bit-for-bit!
// ============================================================================

module win2x2_s2_gen #(
    parameter int CH    = 8,
    parameter int DW    = 12,
    parameter int W_MAX = 504
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 s_clear,
    input  logic [15:0]          img_w,
    input  logic [15:0]          img_h,
    input  logic                 s_valid,
    output logic                 s_ready,
    input  logic [CH*DW-1:0]     s_data,
    // Output 2x2 window: {p11, p10, p01, p00}
    output logic                 m_valid,
    input  logic                 m_ready,
    output logic [4*CH*DW-1:0]   m_win_flat,
    output logic [15:0]          m_lx,
    output logic [15:0]          m_ly,
    output logic                 m_eof
);

    localparam int BEAT_W = CH * DW;
    localparam int NB     = 3;
    localparam int AW     = (W_MAX <= 1) ? 1 : $clog2(W_MAX);

    logic [BEAT_W-1:0] wr_data_g;
    logic              wr_en_bank [0:NB-1];
    logic [AW-1:0]     wr_col_g, rd_col_g;
    logic [BEAT_W-1:0] rd_q_bank [0:NB-1];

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

    function automatic logic [1:0] inc3(input logic [1:0] s);
        if (s == 2'd2) inc3 = 2'd0;
        else           inc3 = s + 2'd1;
    endfunction

    logic [15:0] w2, h2;
    assign w2 = (img_w + 16'd1) >> 1;
    assign h2 = (img_h + 16'd1) >> 1;

    logic [15:0] in_x, in_y, rows_written;
    logic [1:0]  in_slot;
    logic        in_frame_done;

    logic [15:0] lx, ly;
    logic [1:0]  r0_slot, r1_slot;
    logic [15:0] r0_y_r;

    assign s_ready   = (!in_frame_done) && (in_y < (r0_y_r + 16'(NB)));
    logic in_fire;
    assign in_fire   = s_valid && s_ready;
    assign wr_data_g = s_data;
    assign wr_col_g  = in_x[AW-1:0];

    always_comb begin
        for (int b = 0; b < NB; b++)
            wr_en_bank[b] = in_fire && (int'(in_slot) == b);
    end

    // Read FSM: 2 columns (c0 = 2*lx, c1 = min(W-1, 2*lx+1))
    typedef enum logic [1:0] {
        ST_IDLE   = 2'd0,
        ST_RD_C1  = 2'd1,
        ST_CAP_C1 = 2'd2,
        ST_HOLD   = 2'd3
    } st_t;
    st_t st;

    logic [15:0] r1_need_y, c0, c1;
    logic        can_start;
    logic [1:0]  cap_r0, cap_r1;
    logic [BEAT_W-1:0] p00, p01, p10, p11;

    always_comb begin
        r1_need_y = ((ly * 16'd2 + 16'd1) >= img_h) ? (img_h - 16'd1) : (ly * 16'd2 + 16'd1);
        can_start = (rows_written > r1_need_y);
        c0        = lx * 16'd2;
        c1        = ((lx * 16'd2 + 16'd1) >= img_w) ? (img_w - 16'd1) : (lx * 16'd2 + 16'd1);
        rd_col_g  = (st == ST_IDLE) ? c0[AW-1:0] : c1[AW-1:0];
    end

    assign m_valid    = (st == ST_HOLD);
    assign m_win_flat = {p11, p10, p01, p00};
    assign m_lx       = lx;
    assign m_ly       = ly;
    assign m_eof      = (st == ST_HOLD) && (lx == (w2 - 16'd1)) && (ly == (h2 - 16'd1));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_x <= '0; in_y <= '0; rows_written <= '0; in_slot <= '0; in_frame_done <= 1'b0;
            lx <= '0; ly <= '0; r0_slot <= '0; r1_slot <= '0; r0_y_r <= '0;
            cap_r0 <= '0; cap_r1 <= '0; st <= ST_IDLE;
            p00 <= '0; p01 <= '0; p10 <= '0; p11 <= '0;
        end else if (s_clear) begin
            in_x <= '0; in_y <= '0; rows_written <= '0; in_slot <= '0; in_frame_done <= 1'b0;
            lx <= '0; ly <= '0; r0_slot <= '0; r1_slot <= '0; r0_y_r <= '0;
            st <= ST_IDLE;
        end else begin
            if (in_fire) begin
                if (in_x == (img_w - 16'd1)) begin
                    in_x         <= '0;
                    rows_written <= rows_written + 16'd1;
                    if (ly == 16'd0 && in_y <= 16'd1)
                        r1_slot <= in_slot;
                    if (in_y == (img_h - 16'd1)) begin
                        in_y <= '0; in_slot <= '0; in_frame_done <= 1'b1;
                    end else begin
                        in_y    <= in_y + 16'd1;
                        in_slot <= inc3(in_slot);
                    end
                end else begin
                    in_x <= in_x + 16'd1;
                end
            end

            case (st)
                ST_IDLE: begin
                    if (can_start) begin
                        cap_r0 <= r0_slot;
                        cap_r1 <= r1_slot;
                        st     <= ST_RD_C1;
                    end
                end
                ST_RD_C1: begin
                    p00 <= rd_q_bank[cap_r0];
                    p10 <= rd_q_bank[cap_r1];
                    st  <= ST_CAP_C1;
                end
                ST_CAP_C1: begin
                    p01 <= rd_q_bank[cap_r0];
                    p11 <= rd_q_bank[cap_r1];
                    st  <= ST_HOLD;
                end
                ST_HOLD: begin
                    if (m_ready) begin
                        if (lx == (w2 - 16'd1)) begin
                            lx <= '0;
                            if (ly == (h2 - 16'd1)) begin
                                ly            <= '0;
                                r0_slot       <= '0;
                                r1_slot       <= '0;
                                r0_y_r        <= '0;
                                rows_written  <= '0;
                                in_frame_done <= 1'b0;
                            end else begin
                                logic [15:0] next_ly;
                                next_ly = ly + 16'd1;
                                ly      <= next_ly;
                                r0_slot <= inc3(inc3(r0_slot));
                                r0_y_r  <= r0_y_r + 16'd2;
                                if ((next_ly * 16'd2 + 16'd1) < img_h)
                                    r1_slot <= inc3(inc3(r1_slot));
                                else
                                    r1_slot <= inc3(inc3(r0_slot)); // replicate last odd row!
                            end
                        end else begin
                            lx <= lx + 16'd1;
                        end
                        st <= ST_IDLE;
                    end
                end
                default: st <= ST_IDLE;
            endcase
        end
    end

endmodule
