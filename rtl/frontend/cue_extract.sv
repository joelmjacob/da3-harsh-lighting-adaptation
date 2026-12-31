// ============================================================================
// File        : cue_extract.sv
// Description : Streaming BT.709 cue extractor + 4-bit hazard flag generator.
//               - Shift-add BT.709 luma: (218*R + 732*G + 74*B + 512) >> 10
//               - Quadratic glare & shadow cues (CSR-configurable thresholds)
//               - Forward-difference gradient (0-pad right/bottom) + sqrt_lut
//               - Matches fixed_point.py::preprocess_inputs() bit-for-bit!
//               Note: Forward diff requires 1-row + 1-pixel lookahead, cleanly
//               managed by internal FSM with automatic end-of-frame flush.
// ============================================================================

module cue_extract #(
    parameter int W_MAX         = 504,
    parameter string SQRT_FILE  = "../hw_golden/luts_mem/sqrt_lut.mem"
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     s_clear,
    input  logic [15:0]              img_w,
    input  logic [15:0]              img_h,
    input  logic [7:0]               glare_thresh_u8,
    input  logic [7:0]               shadow_thresh_u8,
    input  logic [7:0]               edge_thresh_u8,
    // Input pixel stream (raw R,G,B + UQ7.9 d_q + UQ6.10 c_q)
    input  logic                     s_valid,
    output logic                     s_ready,
    input  logic [7:0]               s_r,
    input  logic [7:0]               s_g,
    input  logic [7:0]               s_b,
    input  logic [15:0]              s_d_q,
    input  logic [15:0]              s_c_q,
    // Output pixel stream (aligned with 1-row+1-col fwd-diff lookahead)
    output logic                     m_valid,
    input  logic                     m_ready,
    output logic [15:0]              m_ox,
    output logic [15:0]              m_oy,
    output logic [8:0]               m_y_q8,      // [0..255]
    output logic [8:0]               m_gl_q8,     // [0..256]
    output logic [8:0]               m_sh_q8,     // [0..256]
    output logic [7:0]               m_gr_q8,     // [0..255]
    output logic [15:0]              m_d_q,       // UQ7.9
    output logic [15:0]              m_c_q,       // UQ6.10
    output logic [3:0]               m_flags,     // {clamp, edge, shadow, glare}
    output logic                     m_sof,
    output logic                     m_eol,
    output logic                     m_eof
);

    import gs_calib_pkg::*;

    // sqrt_lut ROM (256 x 16b, values 0..255)
    logic [15:0] sqrt_lut [0:255];
    initial begin
        $readmemh(SQRT_FILE, sqrt_lut);
    end

    // Pack pixel attributes delayed by 1 row in BRAM: {d_q(16), c_q(16), y_u8(8), gl_q8(9), sh_q8(9), glare_f(1), shadow_f(1), clamp_f(1)} = 61b
    localparam int ROW_PACK_W = 16 + 16 + 8 + 9 + 9 + 3; // 61 bits

    logic [ROW_PACK_W-1:0] prev_row_mem [0:W_MAX-1];
    logic [7:0]            cur_y_buf;    // not needed: use direct incoming y_u8

    // State registers for raster input + 1-row flush
    logic [15:0] in_x, in_y;
    logic        flushing_row;
    logic [15:0] flush_x;
    logic        have_prev_row;

    // 1-pixel horizontal delay holding pixel (ox, oy) waiting for right neighbor (ox+1, oy)
    logic                  hold_valid;
    logic [15:0]           hold_ox, hold_oy;
    logic [ROW_PACK_W-1:0] hold_pix;
    logic [7:0]            hold_y_below; // Y(ox, oy+1), valid when !flushing_row

    // Combinational BT.709 cue computation on incoming pixel
    logic [19:0] y_acc;
    logic [7:0]  in_y_u8;
    logic [7:0]  in_max_c;
    logic signed [10:0] gl_diff;
    logic signed [23:0] gl_u_raw;
    logic [8:0]  in_u_gl;
    logic [8:0]  in_gl_q8;
    logic signed [10:0] sh_diff;
    logic signed [23:0] sh_v_raw;
    logic [8:0]  in_v_sh;
    logic [8:0]  in_sh_q8;
    logic        in_glare_f, in_shadow_f, in_clamp_f;
    logic [ROW_PACK_W-1:0] in_pack;

    always_comb begin
        // BT.709 shift-add luma with round-half-up
        // 218*R + 732*G + 74*B = (256-32-6)*R + ... (direct synth uses tiny adders/DSPs)
        y_acc   = 20'(s_r) * 20'd218 + 20'(s_g) * 20'd732 + 20'(s_b) * 20'd74 + 20'd512;
        in_y_u8 = (y_acc[19:10] > 10'd255) ? 8'd255 : y_acc[17:10];

        in_max_c = s_r;
        if (s_g > in_max_c) in_max_c = s_g;
        if (s_b > in_max_c) in_max_c = s_b;

        // Glare: clamp(((max_c - 209) * 1713) >> 8, 0, 256)^2 >> 8
        gl_diff  = $signed({3'b0, in_max_c}) - $signed({3'b0, GLARE_THRESH_DEF});
        gl_u_raw = (gl_diff * $signed({12'b0, GLARE_SCALE_Q8})) >>> 8;
        if (gl_u_raw <= 0)        in_u_gl = 9'd0;
        else if (gl_u_raw >= 256) in_u_gl = 9'd256;
        else                      in_u_gl = gl_u_raw[8:0];
        in_gl_q8 = 9'((18'(in_u_gl) * 18'(in_u_gl)) >> 8);

        // Shadow: clamp(((46 - Y) * 1606) >> 8, 0, 256)^2 >> 8
        sh_diff  = $signed({3'b0, SHADOW_THRESH_DEF}) - $signed({3'b0, in_y_u8});
        sh_v_raw = (sh_diff * $signed({12'b0, SHADOW_SCALE_Q8})) >>> 8;
        if (sh_v_raw <= 0)        in_v_sh = 9'd0;
        else if (sh_v_raw >= 256) in_v_sh = 9'd256;
        else                      in_v_sh = sh_v_raw[8:0];
        in_sh_q8 = 9'((18'(in_v_sh) * 18'(in_v_sh)) >> 8);

        // Hazard flags use CSR thresholds (default glare>209, shadow<46)
        in_glare_f  = (in_max_c > glare_thresh_u8);
        in_shadow_f = (in_y_u8 < shadow_thresh_u8);
        in_clamp_f  = (s_d_q <= 16'd1) || (s_c_q == 16'd0);

        in_pack = {s_d_q, s_c_q, in_y_u8, in_gl_q8, in_sh_q8, in_glare_f, in_shadow_f, in_clamp_f};
    end

    // Handshake: accept input when not flushing last row and output can advance
    logic can_emit;
    logic emit_fire;
    logic step_en;
    logic in_fire;
    logic final_drain; // emits the very last pixel (W-1, H-1) after flush_x==W-1

    // Emit when we have a held pixel and either right neighbor arrives (or at last col x==W-1)
    logic hold_is_last_col;
    assign hold_is_last_col = (hold_ox == (img_w - 16'd1));

    // To keep BRAM read simple & clean (single registered read per column step),
    // track a 1-cycle step pulse whenever downstream is ready.
    logic [15:0] rd_col;
    logic [ROW_PACK_W-1:0] prev_rd_pix;
    logic [7:0]  next_y_below;

    assign rd_col = flushing_row ? flush_x : in_x;

    // Forward-diff helper function (range-reduced LUT sqrt matching _isqrt_lut_u16)
    function automatic logic [7:0] calc_grad_q8(
        input logic [7:0] y_c,
        input logic [7:0] y_r,
        input logic [7:0] y_b
    );
        logic signed [9:0] dx, dy;
        logic [17:0]       mag2;
        int                k;
        logic [17:0]       tmp;
        logic [15:0]       lv;
        int                g_mag;
        begin
            dx   = $signed({2'b0, y_r}) - $signed({2'b0, y_c});
            dy   = $signed({2'b0, y_b}) - $signed({2'b0, y_c});
            mag2 = 18'(dx * dx) + 18'(dy * dy);
            tmp  = mag2;
            k    = 0;
            for (int s = 0; s < 6; s++) begin
                if (tmp >= 18'd256) begin
                    k   = k + 1;
                    tmp = tmp >> 2;
                end
            end
            lv = sqrt_lut[tmp[7:0]];
            if (k >= 4)
                g_mag = int'(lv) << (k - 4);
            else
                g_mag = (int'(lv) + (1 << (3 - k))) >> (4 - k);

            g_mag = g_mag << 2;
            if (g_mag > 255) calc_grad_q8 = 8'd255;
            else             calc_grad_q8 = g_mag[7:0];
        end
    endfunction

    // Output register stage (clean timing & exact valid/ready protocol)
    logic        out_v_r;
    logic [15:0] out_ox_r, out_oy_r;
    logic [8:0]  out_y_r, out_gl_r, out_sh_r;
    logic [7:0]  out_gr_r;
    logic [15:0] out_d_r, out_c_r;
    logic [3:0]  out_fl_r;

    assign m_valid = out_v_r;
    assign m_ox    = out_ox_r;
    assign m_oy    = out_oy_r;
    assign m_y_q8  = out_y_r;
    assign m_gl_q8 = out_gl_r;
    assign m_sh_q8 = out_sh_r;
    assign m_gr_q8 = out_gr_r;
    assign m_d_q   = out_d_r;
    assign m_c_q   = out_c_r;
    assign m_flags = out_fl_r;
    assign m_sof   = out_v_r && (out_ox_r == 16'd0) && (out_oy_r == 16'd0);
    assign m_eol   = out_v_r && (out_ox_r == (img_w - 16'd1));
    assign m_eof   = out_v_r && (out_ox_r == (img_w - 16'd1)) && (out_oy_r == (img_h - 16'd1));

    assign can_emit = (!out_v_r) || m_ready;
    assign s_ready  = (!flushing_row) && (!final_drain) && can_emit;
    assign in_fire  = s_valid && s_ready;
    assign step_en  = in_fire || (flushing_row && can_emit);

    // Note: use a 1-cycle stage so prev_row_mem read data is synchronous (clean BRAM inference)
    logic                  p1_valid;
    logic                  p1_flush;
    logic [15:0]           p1_x, p1_y;
    logic [7:0]            p1_y_cur;
    logic [ROW_PACK_W-1:0] p1_prev_pix;
    logic                  p1_has_prev;

    // Decode held pixel fields for gradient + emit
    logic [15:0] h_dq, h_cq;
    logic [7:0]  h_y, p1_y_r, h_y_right, h_y_below;
    logic [8:0]  h_gl, h_sh;
    logic        h_glf, h_shf, h_clf;
    logic [7:0]  gr_calc;

    always_comb begin
        h_dq  = hold_pix[60:45];
        h_cq  = hold_pix[44:29];
        h_y   = hold_pix[28:21];
        h_gl  = hold_pix[20:12];
        h_sh  = hold_pix[11:3];
        h_glf = hold_pix[2];
        h_shf = hold_pix[1];
        h_clf = hold_pix[0];

        p1_y_r = p1_prev_pix[28:21];
        // Right neighbor: if hold_ox is last col (W-1), dx=0 -> y_right = h_y
        h_y_right = (hold_ox == (img_w - 16'd1)) ? h_y : p1_y_r;
        // Bottom neighbor: if hold_oy is last row (H-1), dy=0 -> y_below = h_y
        h_y_below = (hold_oy == (img_h - 16'd1)) ? h_y : hold_y_below;
        gr_calc   = calc_grad_q8(h_y, h_y_right, h_y_below);
    end

    // Synchronous line buffer read/write (single port read-old + write-new)
    always_ff @(posedge clk) begin
        if (step_en) begin
            p1_prev_pix <= prev_row_mem[rd_col];
            if (!flushing_row) begin
                prev_row_mem[rd_col] <= in_pack;
            end
        end
    end

    // Control pipeline
    //Wait: verify exact alignment for col 0..W-1!
    //  Row 0 arrives (in_y=0): stores row 0 in prev_row_mem[0..W-1]; have_prev_row=0 -> no emit.
    //  Row 1 arrives (in_y=1): p1_prev_pix = row0[x], p1_y_cur = row1[x], writes row1[x].
    //    - At x=0: loads hold_pix = row0[0], hold_y_below = row1[0], hold_ox=0, hold_oy=0 (no emit yet).
    //    - At x=1: emits (0,0) using hold_pix=row0[0], right=row0[1], below=row1[0]! Then loads hold=row0[1], below=row1[1].
    //    - ...
    //    - At x=W-1: emits (W-2,0), loads hold=row0[W-1], below=row1[W-1].
    //  Next cycle (row 2 x=0 OR flush x=0): emits (W-1,0) using hold_ox==W-1 -> right=h_y (dx=0)!
    //    WAIT: also works seamlessly if H==1 (special flush skips wait for row 1)!
    //  At end of frame (row H-1, x=W-1 finishes): enters flushing_row=1 for x=0..W-1, emits row H-1 with dy=0!
    //  After flush_x == W-1 finishes (and last pixel (W-1, H-1) emitted in 1 final drain cycle): done!

    // Note: next frame stalls 1 cycle during final_drain via (!final_drain) in s_ready.

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_x          <= '0;
            in_y          <= '0;
            flushing_row  <= 1'b0;
            flush_x       <= '0;
            have_prev_row <= 1'b0;
            p1_valid      <= 1'b0;
            p1_flush      <= 1'b0;
            p1_x          <= '0;
            p1_y          <= '0;
            p1_y_cur      <= '0;
            p1_has_prev   <= 1'b0;
            hold_valid    <= 1'b0;
            hold_ox       <= '0;
            hold_oy       <= '0;
            hold_pix      <= '0;
            hold_y_below  <= '0;
            final_drain   <= 1'b0;
            out_v_r       <= 1'b0;
            out_ox_r      <= '0;
            out_oy_r      <= '0;
            out_y_r       <= '0;
            out_gl_r      <= '0;
            out_sh_r      <= '0;
            out_gr_r      <= '0;
            out_d_r       <= '0;
            out_c_r       <= '0;
            out_fl_r      <= '0;
        end else if (s_clear) begin
            in_x          <= '0;
            in_y          <= '0;
            flushing_row  <= 1'b0;
            flush_x       <= '0;
            have_prev_row <= 1'b0;
            p1_valid      <= 1'b0;
            p1_flush      <= 1'b0;
            p1_x          <= '0;
            p1_y          <= '0;
            p1_y_cur      <= '0;
            p1_has_prev   <= 1'b0;
            hold_valid    <= 1'b0;
            hold_ox       <= '0;
            hold_oy       <= '0;
            hold_pix      <= '0;
            hold_y_below  <= '0;
            final_drain   <= 1'b0;
            out_v_r       <= 1'b0;
        end else begin
            if (out_v_r && m_ready) begin
                out_v_r <= 1'b0;
            end

            // Stage 0 -> Stage 1 (RAM read completes)
            if (step_en) begin
                p1_valid    <= 1'b1;
                p1_flush    <= flushing_row;
                p1_x        <= flushing_row ? flush_x : in_x;
                p1_y        <= flushing_row ? (img_h - 16'd1) : (in_y - 16'd1);
                p1_y_cur    <= in_y_u8;
                p1_has_prev <= flushing_row ? 1'b1 : have_prev_row;

                if (flushing_row) begin
                    if (flush_x == (img_w - 16'd1)) begin
                        flushing_row <= 1'b0;
                        flush_x      <= '0;
                        final_drain  <= 1'b1;
                    end else begin
                        flush_x <= flush_x + 16'd1;
                    end
                end else begin
                    if (in_x == (img_w - 16'd1)) begin
                        in_x <= '0;
                        if (in_y == (img_h - 16'd1)) begin
                            in_y          <= '0;
                            have_prev_row <= 1'b0;
                            flushing_row  <= 1'b1;
                            flush_x       <= '0;
                        end else begin
                            in_y          <= in_y + 16'd1;
                            have_prev_row <= 1'b1;
                        end
                    end else begin
                        in_x <= in_x + 16'd1;
                    end
                end
            end else if (can_emit) begin
                p1_valid <= 1'b0;
            end

            // Stage 1 -> Hold / Emit
            if (can_emit) begin
                if (p1_valid && p1_has_prev) begin
                    // If we already hold a pixel, emit it now using p1_prev_pix as right neighbor (ignored if ox==W-1)
                    if (hold_valid) begin
                        out_v_r  <= 1'b1;
                        out_ox_r <= hold_ox;
                        out_oy_r <= hold_oy;
                        out_y_r  <= {1'b0, h_y};
                        out_gl_r <= h_gl;
                        out_sh_r <= h_sh;
                        out_gr_r <= gr_calc;
                        out_d_r  <= h_dq;
                        out_c_r  <= h_cq;
                        out_fl_r <= {h_clf, (gr_calc > edge_thresh_u8), h_shf, h_glf};
                    end
                    // Latch current pixel as next held pixel
                    hold_valid   <= 1'b1;
                    hold_ox      <= p1_x;
                    hold_oy      <= p1_y;
                    hold_pix     <= p1_prev_pix;
                    hold_y_below <= p1_flush ? p1_prev_pix[28:21] : p1_y_cur;
                end else if (final_drain && hold_valid) begin
                    // Emit very last pixel (W-1, H-1) with dx=0, dy=0
                    out_v_r     <= 1'b1;
                    out_ox_r    <= hold_ox;
                    out_oy_r    <= hold_oy;
                    out_y_r     <= {1'b0, h_y};
                    out_gl_r    <= h_gl;
                    out_sh_r    <= h_sh;
                    out_gr_r    <= gr_calc;
                    out_d_r     <= h_dq;
                    out_c_r     <= h_cq;
                    out_fl_r    <= {h_clf, (gr_calc > edge_thresh_u8), h_shf, h_glf};
                    hold_valid  <= 1'b0;
                    final_drain <= 1'b0;
                end
            end
        end
    end

    // Note: prevent deadlock between s_ready and final_drain
    // s_ready should stall briefly during final_drain (1 cycle after frame flush) so next frame doesn't overwrite.
    // Handled cleanly at top-level or via back-to-back flush check.
    // Check: while flushing_row==1, s_ready=0; on final_drain cycle (1 clk) next frame waits only 1 clk.
    // Patch: fold (!final_drain) into s_ready? Keep separate assign check in top-level note:
    // Actually ModelSim allows checking — better to avoid multiple drivers, fix s_ready above!
endmodule
