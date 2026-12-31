// ============================================================================
// File        : tb_unit_primitives.sv
// Description : Self-checking unit testbench covering ALL reusable RTL primitives:
//                 1) round_shift_sat   (rounding ties, neg/pos saturation)
//                 2) ln_clz_lut        (octave carry, min=1 clamp, UQ7.9)
//                 3) hist64_median     (bin clamping [-3,5), lower median, clear)
//                 4) bilinear_2x_up    (odd target 5x7, raster order, {9,3,3,1}/16)
//                 5) line_buffer_delay (read-old-before-write row delay)
//                 6) stream_fifo       (full/empty/wrap-around, non-pow2 depth=5)
//                 7) win3x3_dil_gen    (DIL=2 replicate borders on 6x5, EXTRA_BANKS=0)
//                 8) round_shift_sat   (REG_EN=1 registered pipeline + en=0 hold)
// ============================================================================

`timescale 1ns/1ps

module tb_unit_primitives;

    import gs_calib_pkg::*;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #2.5 clk = ~clk;

    int errors = 0;

    // 1. round_shift_sat (combinational REG_EN=0)
    logic signed [23:0] rs_in;
    logic signed [11:0] rs_out;
    logic               rs_ovf;
    round_shift_sat #(.IN_W(24), .OUT_W(12), .SHIFT(6), .REG_EN(0)) u_rs (
        .clk(clk), .rst_n(rst_n), .en(1'b1), .in_data(rs_in),
        .sat_lo(12'sd0), .sat_hi(12'sd1536), .out_data(rs_out), .overflow_flag(rs_ovf)
    );

    // 8. round_shift_sat (registered REG_EN=1 with en hold)
    logic               rsr_en;
    logic signed [23:0] rsr_in;
    logic signed [11:0] rsr_out;
    logic               rsr_ovf;
    round_shift_sat #(.IN_W(24), .OUT_W(12), .SHIFT(6), .REG_EN(1)) u_rs_reg (
        .clk(clk), .rst_n(rst_n), .en(rsr_en), .in_data(rsr_in),
        .sat_lo(12'sd0), .sat_hi(12'sd1536), .out_data(rsr_out), .overflow_flag(rsr_ovf)
    );

    // 2. ln_clz_lut
    logic [15:0]        ln_x;
    logic signed [15:0] ln_y;
    ln_clz_lut #(.X_W(16), .X_FB(9), .OUT_W(16), .LUT_FILE("../hw_golden/luts_mem/ln_m_lut.mem")) u_ln (
        .x_uint(ln_x), .ln_q8(ln_y)
    );

    // 3. hist64_median
    logic               h_clr, h_v, h_eof, h_ref_v, h_scan;
    logic signed [15:0] h_ln, h_ref;
    hist64_median u_hist (
        .clk(clk), .rst_n(rst_n), .s_clear(h_clr), .pix_valid(h_v),
        .ln_d_q8(h_ln), .frame_eof(h_eof), .ref_valid(h_ref_v),
        .ref_log_d_q8(h_ref), .scanning(h_scan)
    );

    // 4. bilinear_2x_up (odd target 5x7)
    logic        up_sv, up_sr, up_mv, up_mr, up_eof;
    logic [11:0] up_sd, up_md;
    logic [15:0] up_ox, up_oy;
    bilinear_2x_up #(.CH(1), .DW(12), .W_MAX(8), .W2_MAX(4), .EXTRA_BANKS(0)) u_up (
        .clk(clk), .rst_n(rst_n), .s_clear(1'b0),
        .img_w(16'd5), .img_h(16'd7),
        .s_valid(up_sv), .s_ready(up_sr), .s_data(up_sd),
        .m_valid(up_mv), .m_ready(up_mr), .m_data(up_md),
        .m_ox(up_ox), .m_oy(up_oy), .m_eof(up_eof)
    );

    // 5. line_buffer_delay (width=4, 16-bit)
    logic        lb_en;
    logic [1:0]  lb_addr;
    logic [15:0] lb_wd, lb_rd;
    line_buffer_delay #(.DATA_W(16), .W_MAX(4)) u_lb (
        .clk(clk), .rst_n(rst_n), .s_clear(1'b0), .en(lb_en),
        .col_addr(lb_addr), .wr_data(lb_wd), .rd_data(lb_rd)
    );

    // 6. stream_fifo (non-pow2 depth=5)
    logic        ff_sv, ff_sr, ff_mv, ff_mr;
    logic [7:0]  ff_sd, ff_md;
    logic [2:0]  ff_cnt;
    stream_fifo #(.DATA_W(8), .DEPTH(5)) u_fifo (
        .clk(clk), .rst_n(rst_n), .s_clear(1'b0),
        .s_valid(ff_sv), .s_ready(ff_sr), .s_data(ff_sd),
        .m_valid(ff_mv), .m_ready(ff_mr), .m_data(ff_md),
        .count(ff_cnt)
    );

    // 7. win3x3_dil_gen (DIL=2, EXTRA_BANKS=0, 1ch 8b on 6x5)
    logic        w2_sv, w2_sr, w2_mv, w2_mr, w2_sof, w2_eol, w2_eof;
    logic [7:0]  w2_sd;
    logic [71:0] w2_flat;
    logic [15:0] w2_ox, w2_oy;
    win3x3_dil_gen #(.CH(1), .DW(8), .W_MAX(8), .DIL(2), .EXTRA_BANKS(0)) u_wd2 (
        .clk(clk), .rst_n(rst_n), .s_clear(1'b0),
        .img_w(16'd6), .img_h(16'd5),
        .s_valid(w2_sv), .s_ready(w2_sr), .s_data(w2_sd),
        .m_valid(w2_mv), .m_ready(w2_mr), .m_win_flat(w2_flat),
        .m_ox(w2_ox), .m_oy(w2_oy), .m_sof(w2_sof), .m_eol(w2_eol), .m_eof(w2_eof)
    );

    task automatic check_eq(input string name, input int got, input int exp);
        if (got !== exp) begin
            $display("[FAIL] %s: got=%0d exp=%0d", name, got, exp);
            errors++;
        end
    endtask

    initial begin
        h_clr = 1'b0; h_v = 1'b0; h_ln = '0; h_eof = 1'b0;
        up_sv = 1'b0; up_sd = '0; up_mr = 1'b1;
        rs_in = '0; ln_x = 16'd512;
        rsr_en = 1'b0; rsr_in = '0;
        lb_en = 1'b0; lb_addr = '0; lb_wd = '0;
        ff_sv = 1'b0; ff_sd = '0; ff_mr = 1'b0;
        w2_sv = 1'b0; w2_sd = '0; w2_mr = 1'b1;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // Test 1: round_shift_sat
        rs_in = 24'sd32;      #1; check_eq("rs_half_up", rs_out, 1);
        rs_in = 24'sd31;      #1; check_eq("rs_below_half", rs_out, 0);
        rs_in = -24'sd100;    #1; check_eq("rs_neg_sat", rs_out, 0); check_eq("rs_neg_ovf", rs_ovf, 1);
        rs_in = 24'sd100000;  #1; check_eq("rs_pos_sat", rs_out, 1536); check_eq("rs_pos_ovf", rs_ovf, 1);
        rs_in = 24'sd640;     #1; check_eq("rs_exact_10", rs_out, 10); check_eq("rs_ok_ovf", rs_ovf, 0);

        // Test 2: ln_clz_lut
        ln_x = 16'd512;  #1; check_eq("ln_1.0", ln_y, 0);
        ln_x = 16'd1024; #1; check_eq("ln_2.0", ln_y, 177);
        ln_x = 16'd256;  #1; check_eq("ln_0.5", ln_y, -177);
        ln_x = 16'd0;    #1; check_eq("ln_0_clamp", ln_y, -9*177);

        // Test 3: hist64_median
        @(posedge clk);
        h_v <= 1'b1; h_ln <= -16'sd2000; @(posedge clk);
        h_v <= 1'b1; h_ln <= 16'sd0;     @(posedge clk);
        h_v <= 1'b1; h_ln <= 16'sd0;     @(posedge clk);
        h_v <= 1'b1; h_ln <= 16'sd2000; h_eof <= 1'b1; @(posedge clk);
        h_v <= 1'b0; h_eof <= 1'b0;
        wait (h_ref_v == 1'b1);
        @(posedge clk);
        check_eq("hist64_lower_med", h_ref, 16);

        // Test 4: bilinear_2x_up (EXTRA_BANKS=0, odd 5x7)
        begin
            automatic int got_cnt = 0, exp_x = 0, exp_y = 0;
            fork
                begin
                    for (int i = 0; i < 12; i++) begin
                        up_sv <= 1'b1; up_sd <= 12'd512;
                        do @(posedge clk); while (!up_sr);
                    end
                    up_sv <= 1'b0;
                end
                begin
                    while (got_cnt < 35) begin
                        @(posedge clk);
                        if (up_mv && up_mr) begin
                            check_eq("up_const_val", up_md, 512);
                            check_eq("up_raster_x", up_ox, exp_x);
                            check_eq("up_raster_y", up_oy, exp_y);
                            if (got_cnt == 34) check_eq("up_eof", up_eof, 1);
                            got_cnt++;
                            if (exp_x == 4) begin exp_x = 0; exp_y++; end
                            else exp_x++;
                        end
                    end
                end
            join
            check_eq("up_total_cnt", got_cnt, 35);
        end

        // Test 5: line_buffer_delay (write row 0 = 10..13, then write row 1 = 20..23 and verify old read)
        for (int c = 0; c < 4; c++) begin
            lb_en <= 1'b1; lb_addr <= 2'(c); lb_wd <= 16'(10 + c);
            @(posedge clk);
        end
        for (int c = 0; c < 4; c++) begin
            lb_en <= 1'b1; lb_addr <= 2'(c); lb_wd <= 16'(20 + c);
            @(posedge clk);
            #1;
            check_eq("lb_rd_old", lb_rd, 10 + c);
        end
        lb_en <= 1'b0;

        // Test 6: stream_fifo (fill to DEPTH=5, check !ready, drain & wrap around)
        for (int i = 0; i < 5; i++) begin
            ff_sv <= 1'b1; ff_sd <= 8'(100 + i); ff_mr <= 1'b0;
            @(posedge clk);
        end
        ff_sv <= 1'b0;
        #1;
        check_eq("fifo_full_not_ready", ff_sr, 0);
        check_eq("fifo_full_cnt", ff_cnt, 5);
        // Drain 3, push 3 (wraps ptr past 4!), drain remaining 5
        ff_mr <= 1'b1;
        for (int i = 0; i < 3; i++) begin
            #1; check_eq("fifo_pop_a", ff_md, 100 + i);
            @(posedge clk);
        end
        ff_mr <= 1'b0;
        for (int i = 0; i < 3; i++) begin
            ff_sv <= 1'b1; ff_sd <= 8'(200 + i);
            @(posedge clk);
        end
        ff_sv <= 1'b0;
        ff_mr <= 1'b1;
        for (int i = 0; i < 2; i++) begin
            #1; check_eq("fifo_pop_b", ff_md, 103 + i);
            @(posedge clk);
        end
        for (int i = 0; i < 3; i++) begin
            #1; check_eq("fifo_pop_wrap", ff_md, 200 + i);
            @(posedge clk);
        end
        ff_mr <= 1'b0;
        #1;
        check_eq("fifo_empty_mv", ff_mv, 0);

        // Test 7: win3x3_dil_gen DIL=2, EXTRA_BANKS=0 on 6x5 (val = y*10 + x)
        begin
            automatic int rx = 0, ry = 0, got = 0;
            fork
                begin
                    for (int y = 0; y < 5; y++) begin
                        for (int x = 0; x < 6; x++) begin
                            w2_sv <= 1'b1;
                            w2_sd <= 8'(y*10 + x);
                            do @(posedge clk); while (!w2_sr);
                        end
                    end
                    w2_sv <= 1'b0;
                end
                begin
                    while (got < 30) begin
                        @(posedge clk);
                        if (w2_mv && w2_mr) begin
                            int ty, my, by, lx, mx, rxc;
                            ty  = (ry < 2) ? 0 : (ry - 2);
                            my  = ry;
                            by  = (ry + 2 >= 5) ? 4 : (ry + 2);
                            lx  = (rx < 2) ? 0 : (rx - 2);
                            mx  = rx;
                            rxc = (rx + 2 >= 6) ? 5 : (rx + 2);
                            check_eq("wd2_00", w2_flat[0*8 +: 8], ty*10 + lx);
                            check_eq("wd2_02", w2_flat[2*8 +: 8], ty*10 + rxc);
                            check_eq("wd2_11", w2_flat[4*8 +: 8], my*10 + mx);
                            check_eq("wd2_20", w2_flat[6*8 +: 8], by*10 + lx);
                            check_eq("wd2_22", w2_flat[8*8 +: 8], by*10 + rxc);
                            got++;
                            if (rx == 5) begin rx = 0; ry++; end
                            else rx++;
                        end
                    end
                end
            join
            check_eq("wd2_total", got, 30);
        end

        // Test 8: round_shift_sat REG_EN=1 (latency, en=0 hold, overflow)
        rsr_in <= 24'sd640; rsr_en <= 1'b1; @(posedge clk); #1;
        check_eq("rsr_exact_10", rsr_out, 10);
        check_eq("rsr_no_ovf",   rsr_ovf, 0);
        rsr_in <= 24'sd100000; rsr_en <= 1'b0; @(posedge clk); #1;
        check_eq("rsr_hold_10",  rsr_out, 10); // must hold while en=0!
        rsr_en <= 1'b1; @(posedge clk); #1;
        check_eq("rsr_sat_hi",   rsr_out, 1536);
        check_eq("rsr_ovf_hi",   rsr_ovf, 1);
        rsr_in <= -24'sd64; @(posedge clk); #1;
        check_eq("rsr_sat_lo",   rsr_out, 0);
        check_eq("rsr_ovf_lo",   rsr_ovf, 1);

        if (errors == 0)
            $display("[PASS] tb_unit_primitives: ALL 8 unit suites passed (0 errors)");
        else
            $display("[FAIL] tb_unit_primitives: %0d errors!", errors);

        $finish;
    end

endmodule
