// ============================================================================
// File        : tb_glare_shadow_top.sv
// Description : Tape-out/release-grade self-checking testbench for
//               glare_shadow_conf_calib_top (ModelSim 2020.1):
//                 - Continuous AXI4-Stream & AXI4-Lite protocol/stability/X-Z checker
//                 - AXI4-Lite CSR contract sweep (reset, wstrb, W1C, RO, unmapped, en=0)
//                 - Mode 0 (Bypass + Flags) 0-LSB exact check + custom CUE_THRESH test
//                 - Mode 1 (Analytic Opt 4) 0-LSB exact check + custom ANALYTIC_GAIN test
//                 - Mode 2 (Track A-2 CNN)  0-LSB exact check
//                 - Mode 2 bursty valid/ready backpressure stress
//                 - Mode 2 odd-dimension 21x19 padding/crop check
//                 - Mode 2 multi-frame video streaming (use_ext_ref_log_d=0: t-1 -> t hist64!)
//                 - Mode 2 mid-frame soft_reset recovery check
//                 - Runtime weight/bias reload via CSR 0x1C/0x20
//                 - Parameterized compact config support (EXTRA_BANKS=0, INCLUDE_DEPTH_FIFO=0)
//                 - Full-frame regression support (504x266, 504x504, 504x280)
// ============================================================================

`timescale 1ns/1ps

module tb_glare_shadow_top;

    import gs_calib_pkg::*;

    parameter int H_MAX_TB             = 64;
    parameter int W_MAX_TB             = 64;
    parameter int EXTRA_BANKS_TB       = 1;
    parameter int INCLUDE_DEPTH_TB     = 1;
    parameter string VEC_IN            = "../hw_golden/vectors/smoke_64x64_in.mem";
    parameter string VEC_EXP0          = "../hw_golden/vectors/smoke_64x64_mode0_exp.mem";
    parameter string VEC_EXP1          = "../hw_golden/vectors/smoke_64x64_mode1_exp.mem";
    parameter string VEC_EXP2          = "../hw_golden/vectors/smoke_64x64_exp.mem";
    parameter int IMG_W_TB             = 64;
    parameter int IMG_H_TB             = 64;
    parameter int REF_EXT_TB           = -16;
    parameter string ODD_IN            = "../hw_golden/vectors/odd_19x21_in.mem";
    parameter string ODD_EXP           = "../hw_golden/vectors/odd_19x21_exp.mem";
    parameter int ODD_W                = 21;
    parameter int ODD_H                = 19;
    parameter int ODD_REF_EXT          = 336;
    parameter int RUN_EXT_TESTS        = 1;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #2.5 clk = ~clk; // 200 MHz

    // AXI4-Lite
    logic [7:0]  awaddr;
    logic        awvalid, awready;
    logic [31:0] wdata;
    logic [3:0]  wstrb;
    logic        wvalid, wready;
    logic [1:0]  bresp;
    logic        bvalid, bready;
    logic [7:0]  araddr;
    logic        arvalid, arready;
    logic [31:0] rdata;
    logic [1:0]  rresp;
    logic        rvalid, rready;

    // AXI4-Stream
    logic        s_tvalid, s_tready, s_tlast, s_tuser;
    logic [55:0] s_tdata;
    logic        m_tvalid, m_tready, m_tlast, m_tuser;
    logic [35:0] m_tdata;

    glare_shadow_conf_calib_top #(
        .H_MAX             (H_MAX_TB),
        .W_MAX             (W_MAX_TB),
        .SKIP_ROWS_CAP     (42),
        .EXTRA_BANKS       (EXTRA_BANKS_TB),
        .INCLUDE_DEPTH_FIFO(INCLUDE_DEPTH_TB),
        .W_MEM_DIR         ("../hw_golden/weights_mem"),
        .LUT_MEM_DIR       ("../hw_golden/luts_mem")
    ) dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .s_axil_awaddr (awaddr),  .s_axil_awvalid(awvalid), .s_axil_awready(awready),
        .s_axil_wdata  (wdata),   .s_axil_wstrb  (wstrb),   .s_axil_wvalid (wvalid), .s_axil_wready(wready),
        .s_axil_bresp  (bresp),   .s_axil_bvalid (bvalid),  .s_axil_bready (bready),
        .s_axil_araddr (araddr),  .s_axil_arvalid(arvalid), .s_axil_arready(arready),
        .s_axil_rdata  (rdata),   .s_axil_rresp  (rresp),   .s_axil_rvalid (rvalid), .s_axil_rready(rready),
        .s_axis_tvalid (s_tvalid),.s_axis_tready (s_tready),.s_axis_tdata  (s_tdata),
        .s_axis_tlast  (s_tlast), .s_axis_tuser  (s_tuser),
        .m_axis_tvalid (m_tvalid),.m_axis_tready (m_tready),.m_axis_tdata  (m_tdata),
        .m_axis_tlast  (m_tlast), .m_axis_tuser  (m_tuser)
    );

    // Continuous AXI4-Stream + AXI4-Lite protocol/stability/X-Z checker
    int proto_errors;
    axi_protocol_checker #(.S_DATA_W(56), .M_DATA_W(36)) u_proto (
        .clk(clk), .rst_n(rst_n),
        .awvalid(awvalid), .awready(awready), .wvalid(wvalid), .wready(wready),
        .bresp(bresp), .bvalid(bvalid), .bready(bready),
        .arvalid(arvalid), .arready(arready), .rdata(rdata), .rresp(rresp), .rvalid(rvalid), .rready(rready),
        .s_tvalid(s_tvalid), .s_tready(s_tready), .s_tdata(s_tdata), .s_tlast(s_tlast), .s_tuser(s_tuser),
        .m_tvalid(m_tvalid), .m_tready(m_tready), .m_tdata(m_tdata), .m_tlast(m_tlast), .m_tuser(m_tuser),
        .proto_errors(proto_errors)
    );

    localparam int MAX_PX = H_MAX_TB * W_MAX_TB;
    logic [55:0] stim_mem  [0:MAX_PX-1];
    logic [35:0] exp0_mem  [0:MAX_PX-1];
    logic [35:0] exp1_mem  [0:MAX_PX-1];
    logic [35:0] exp2_mem  [0:MAX_PX-1];
    logic [55:0] odd_in_m  [0:ODD_W*ODD_H-1];
    logic [35:0] odd_exp_m [0:ODD_W*ODD_H-1];

    int total_errors = 0;

    task automatic axil_write_strb(input logic [7:0] addr, input logic [31:0] val, input logic [3:0] strb);
        begin
            @(posedge clk);
            awaddr <= addr; awvalid <= 1'b1;
            wdata  <= val;  wstrb   <= strb; wvalid <= 1'b1;
            bready <= 1'b0; // deliberately stall bready 1 cycle so checker tests BVALID stability!
            do @(posedge clk); while (!(awready && wready));
            awvalid <= 1'b0; wvalid <= 1'b0;
            do @(posedge clk); while (!bvalid);
            @(posedge clk);
            bready <= 1'b1;
            @(posedge clk);
            bready <= 1'b0;
        end
    endtask

    task automatic axil_write(input logic [7:0] addr, input logic [31:0] val);
        axil_write_strb(addr, val, 4'hF);
    endtask

    task automatic axil_read(input logic [7:0] addr, output logic [31:0] val);
        begin
            @(posedge clk);
            araddr <= addr; arvalid <= 1'b1; rready <= 1'b0; // stall rready 1 cyc -> checker tests RVALID/RDATA stability!
            do @(posedge clk); while (!arready);
            arvalid <= 1'b0;
            do @(posedge clk); while (!rvalid);
            @(posedge clk);
            val    = rdata;
            rready <= 1'b1;
            @(posedge clk);
            rready <= 1'b0;
        end
    endtask

    function automatic logic [35:0] mask_expected_d(input logic [35:0] w_exp, input logic [1:0] mode);
        if (mode == MODE_CNN && INCLUDE_DEPTH_TB == 0)
            mask_expected_d = {w_exp[35:32], 16'd0, w_exp[15:0]};
        else
            mask_expected_d = w_exp;
    endfunction

    task automatic run_frame_check(
        input string test_name,
        input logic [1:0] mode,
        input int    w,
        input int    h,
        input int    ref_ext_val,
        input bit    use_ext_ref,
        input bit    do_soft_rst,
        input bit    use_odd_arr,
        input int    exp_sel,       // 0=exp0, 1=exp1, 2=exp2, 3=odd_exp
        input bit    stress_bp,
        input bit    check_data,
        output int   mismatch_cnt,
        output int   latency_cyc,
        output int   total_cyc
    );
        int npx, cyc, first_in_cyc, first_out_cyc, last_out_cyc;
        int sent, rcvd, local_err, max_c_diff, seed;
        logic [35:0] exp_word, got_word;
        bit stop_clk;
        begin
            npx = w * h; local_err = 0; max_c_diff = 0;
            first_in_cyc = -1; first_out_cyc = -1; last_out_cyc = -1;
            cyc = 0; sent = 0; rcvd = 0; stop_clk = 0;
            seed = 32'h1234_5678 + mode * 17 + stress_bp * 99;

            if (do_soft_rst) begin
                axil_write(CSR_CTRL, 32'h0000_0010);
                repeat (4) @(posedge clk);
                axil_write(CSR_FRAME_DIM, {16'(h), 16'(w)});
                axil_write(CSR_REF_LOG_D_EXT, 32'(ref_ext_val & 32'hFFFF));
            end
            axil_write(CSR_CTRL, {28'd0, use_ext_ref, mode, 1'b1});
            repeat (2) @(posedge clk);

            fork
                begin
                    while (!stop_clk) begin
                        @(posedge clk);
                        cyc++;
                        if (cyc > npx * 50 + 250000) begin
                            $display("[TIMEOUT] %s: sent=%0d/%0d rcvd=%0d/%0d", test_name, sent, npx, rcvd, npx);
                            local_err++;
                            stop_clk = 1;
                        end
                    end
                end
                begin
                    while (sent < npx && !stop_clk) begin
                        if (stress_bp && (($urandom(seed) % 3) == 0)) begin
                            s_tvalid <= 1'b0;
                            repeat (1 + ($urandom(seed) % 10)) @(posedge clk);
                        end else begin
                            s_tvalid <= 1'b1;
                            s_tdata  <= use_odd_arr ? odd_in_m[sent] : stim_mem[sent];
                            s_tuser  <= (sent == 0);
                            s_tlast  <= ((sent % w) == (w - 1));
                            do @(posedge clk); while (!s_tready && !stop_clk);
                            if (first_in_cyc < 0) first_in_cyc = cyc;
                            sent++;
                        end
                    end
                    s_tvalid <= 1'b0; s_tuser <= 1'b0; s_tlast <= 1'b0;
                end
                begin
                    automatic int bp_cnt = 0;
                    while (rcvd < npx && !stop_clk) begin
                        if (stress_bp) begin
                            if (bp_cnt > 0) begin m_tready <= 1'b0; bp_cnt--; end
                            else if (($urandom(seed) % 4) == 0) begin m_tready <= 1'b0; bp_cnt = 2 + ($urandom(seed) % 12); end
                            else m_tready <= 1'b1;
                        end else m_tready <= 1'b1;

                        @(posedge clk);
                        if (m_tvalid && m_tready) begin
                            if (first_out_cyc < 0) first_out_cyc = cyc;
                            last_out_cyc = cyc;
                            got_word = m_tdata;
                            case (exp_sel)
                                0: exp_word = mask_expected_d(exp0_mem[rcvd], mode);
                                1: exp_word = mask_expected_d(exp1_mem[rcvd], mode);
                                2: exp_word = mask_expected_d(exp2_mem[rcvd], mode);
                                default: exp_word = mask_expected_d(odd_exp_m[rcvd], mode);
                            endcase
                            if (m_tuser !== (rcvd == 0)) local_err++;
                            if (m_tlast !== ((rcvd % w) == (w - 1))) local_err++;
                            if (check_data && (got_word !== exp_word)) begin
                                int dg;
                                dg = int'(got_word[15:0]) - int'(exp_word[15:0]);
                                if (dg < 0) dg = -dg;
                                if (dg > max_c_diff) max_c_diff = dg;
                                if (local_err < 10)
                                    $display("[MISMATCH] %s px=%0d: got=%h exp=%h", test_name, rcvd, got_word, exp_word);
                                local_err++;
                            end
                            rcvd++;
                        end
                    end
                    m_tready <= 1'b1;
                    stop_clk = 1;
                end
            join

            mismatch_cnt = local_err;
            latency_cyc  = (first_out_cyc >= 0 && first_in_cyc >= 0) ? (first_out_cyc - first_in_cyc) : -1;
            total_cyc    = (last_out_cyc >= 0 && first_in_cyc >= 0) ? (last_out_cyc - first_in_cyc + 1) : -1;

            if (local_err == 0)
                $display("[PASS] %-30s | %0dx%0d (%0d px) | %s | lat=%0d cyc | tot=%0d cyc | II=%.2f",
                         test_name, w, h, npx, check_data ? "0-LSB EXACT!" : "FRAMING OK  ",
                         latency_cyc, total_cyc, real'(total_cyc) / real'(npx));
            else begin
                $display("[FAIL] %-30s | %0d err (max_c_diff=%0d LSB) | lat=%0d | tot=%0d",
                         test_name, local_err, max_c_diff, latency_cyc, total_cyc);
                total_errors += local_err;
            end
        end
    endtask

    int skip_peak = 0;
    always @(posedge clk) begin
        if (rst_n && int'(dut.u_cnn.skip_cnt) > skip_peak)
            skip_peak = int'(dut.u_cnn.skip_cnt);
    end

    initial begin
        logic [31:0] rd_val;
        int err_cnt, lat, tot;

        awaddr = '0; awvalid = 1'b0; wdata = '0; wstrb = '0; wvalid = 1'b0; bready = 1'b0;
        araddr = '0; arvalid = 1'b0; rready = 1'b0;
        s_tvalid = 1'b0; s_tdata = '0; s_tlast = 1'b0; s_tuser = 1'b0; m_tready = 1'b1;

        $readmemh(VEC_IN,   stim_mem);
        $readmemh(VEC_EXP0, exp0_mem);
        $readmemh(VEC_EXP1, exp1_mem);
        $readmemh(VEC_EXP2, exp2_mem);
        if (RUN_EXT_TESTS != 0) begin
            $readmemh(ODD_IN,  odd_in_m);
            $readmemh(ODD_EXP, odd_exp_m);
        end

        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        // CSR contract sweep (reset, wstrb, unmapped, RO, en=0 gating)
        axil_read(CSR_FRAME_DIM, rd_val);
        if (rd_val !== {16'd280, 16'd504}) begin $display("[FAIL] CSR reset DIM=%h", rd_val); total_errors++; end
        axil_write_strb(CSR_FRAME_DIM, 32'h0000_0040, 4'b0001); // byte-0 only!
        axil_read(CSR_FRAME_DIM, rd_val);
        if (rd_val !== 32'h0118_0140) begin $display("[FAIL] CSR wstrb DIM=%h exp=01180140", rd_val); total_errors++; end
        axil_read(8'hFC, rd_val);
        if (rd_val !== 32'd0) begin $display("[FAIL] CSR unmapped read=%h", rd_val); total_errors++; end
        axil_write(CSR_REF_LOG_D_OBS, 32'hDEAD_BEEF); // must be ignored (RO)!
        axil_read(CSR_REF_LOG_D_OBS, rd_val);
        if (rd_val !== 32'd0) begin $display("[FAIL] CSR RO OBS mutated=%h", rd_val); total_errors++; end
        axil_write(CSR_CTRL, 32'h0000_0000); // en=0 -> s_tready must be 0
        repeat (2) @(posedge clk);
        if (s_tready !== 1'b0) begin $display("[FAIL] en=0 did not gate s_tready"); total_errors++; end
        else $display("[PASS] AXI4-Lite CSR contract sweep (reset, wstrb, RO, unmapped, en=0)");

        // Tests 1-3: Modes 0, 1, 2 bit-exact
        run_frame_check("Mode0_Bypass_Flags",  MODE_BYPASS,   IMG_W_TB, IMG_H_TB, REF_EXT_TB, 1'b1, 1'b1, 1'b0, 0, 1'b0, 1'b1, err_cnt, lat, tot);
        run_frame_check("Mode1_Analytic_Opt4", MODE_ANALYTIC, IMG_W_TB, IMG_H_TB, REF_EXT_TB, 1'b1, 1'b1, 1'b0, 1, 1'b0, 1'b1, err_cnt, lat, tot);
        run_frame_check("Mode2_CNN_Clean",     MODE_CNN,      IMG_W_TB, IMG_H_TB, REF_EXT_TB, 1'b1, 1'b1, 1'b0, 2, 1'b0, 1'b1, err_cnt, lat, tot);

        axil_read(CSR_STATUS, rd_val);
        if (rd_val !== 32'h0000_000A) begin $display("[FAIL] STATUS=%h exp=0000000a", rd_val); total_errors++; end
        axil_write(CSR_STATUS, 32'h0000_0002); // W1C frame_done!
        axil_read(CSR_STATUS, rd_val);
        if (rd_val[1] !== 1'b0) begin $display("[FAIL] STATUS W1C failed: %h", rd_val); total_errors++; end
        else $display("[PASS] STATUS=0x0a verified + W1C frame_done clear OK");

        axil_read(CSR_REF_LOG_D_OBS, rd_val);
        if ($signed(rd_val[15:0]) !== $signed(REF_EXT_TB[15:0])) begin
            $display("[FAIL] REF_LOG_D_OBS got=%0d exp=%0d", $signed(rd_val[15:0]), $signed(REF_EXT_TB[15:0]));
            total_errors++;
        end else $display("[PASS] hist64 REF_LOG_D_OBS exact match: %0d (Q4.8)", $signed(rd_val[15:0]));

        if (RUN_EXT_TESTS != 0) begin
            // Test 4: Bursty backpressure
            run_frame_check("Mode2_CNN_RandBP", MODE_CNN, IMG_W_TB, IMG_H_TB, REF_EXT_TB, 1'b1, 1'b1, 1'b0, 2, 1'b1, 1'b1, err_cnt, lat, tot);

            // Test 5: Odd dimensions 21x19
            run_frame_check("Mode2_CNN_Odd_21x19", MODE_CNN, ODD_W, ODD_H, ODD_REF_EXT, 1'b1, 1'b1, 1'b1, 3, 1'b0, 1'b1, err_cnt, lat, tot);

            // Test 6: Multi-frame video streaming (use_ext_ref=0: Frame 0 seeds REF_EXT=0 & learns -16; Frame 1 uses -16 automatically -> 0-LSB EXACT!)
            run_frame_check("Mode2_Video_Frm0_Seed", MODE_CNN, IMG_W_TB, IMG_H_TB, 0, 1'b0, 1'b1, 1'b0, 2, 1'b0, 1'b0, err_cnt, lat, tot);
            repeat (100) @(posedge clk); // allow 64-cycle hist64 scan to publish REF_LOG_D_OBS=-16
            axil_read(CSR_REF_LOG_D_OBS, rd_val);
            if ($signed(rd_val[15:0]) !== $signed(REF_EXT_TB[15:0])) begin
                $display("[FAIL] Video Frm0 hist64 OBS=%0d exp=%0d", $signed(rd_val[15:0]), $signed(REF_EXT_TB[15:0]));
                total_errors++;
            end
            run_frame_check("Mode2_Video_Frm1_AutoRef", MODE_CNN, IMG_W_TB, IMG_H_TB, 0, 1'b0, 1'b0, 1'b0, 2, 1'b0, 1'b1, err_cnt, lat, tot);

            // Test 7: Mid-frame soft_reset recovery
            axil_write(CSR_CTRL, 32'h0000_0010);
            repeat (4) @(posedge clk);
            axil_write(CSR_FRAME_DIM, {16'(IMG_H_TB), 16'(IMG_W_TB)});
            axil_write(CSR_REF_LOG_D_EXT, 32'(REF_EXT_TB & 32'hFFFF));
            axil_write(CSR_CTRL, {28'd0, 1'b1, MODE_CNN, 1'b1});
            for (int k = 0; k < 1000; k++) begin
                s_tvalid <= 1'b1; s_tdata <= stim_mem[k];
                s_tuser <= (k == 0); s_tlast <= ((k % IMG_W_TB) == (IMG_W_TB - 1));
                do @(posedge clk); while (!s_tready);
            end
            s_tvalid <= 1'b0; s_tuser <= 1'b0; s_tlast <= 1'b0;
            axil_write(CSR_CTRL, 32'h0000_0010); // abort mid-frame!
            repeat (6) @(posedge clk);
            axil_read(CSR_STATUS, rd_val);
            if (rd_val[1:0] !== 2'b00 || rd_val[3] !== 1'b0) begin
                $display("[FAIL] Mid-frame soft_reset STATUS=%h", rd_val); total_errors++;
            end else $display("[PASS] Mid-frame soft_reset cleanly cleared FSMs & STATUS=0x%02h", rd_val[7:0]);
            run_frame_check("Mode2_PostReset_Recovery", MODE_CNN, IMG_W_TB, IMG_H_TB, REF_EXT_TB, 1'b1, 1'b1, 1'b0, 2, 1'b0, 1'b1, err_cnt, lat, tot);

            // Test 8: Custom ANALYTIC_GAIN override (Mode 1 min_mult=256 => output equals raw conf!)
            axil_write(CSR_ANALYTIC_GAIN, {5'd0, 9'd256, 9'd115, 9'd141});
            run_frame_check("Mode1_CustomGain_Min256", MODE_ANALYTIC, IMG_W_TB, IMG_H_TB, REF_EXT_TB, 1'b1, 1'b1, 1'b0, 0, 1'b0, 1'b1, err_cnt, lat, tot);
            axil_write(CSR_ANALYTIC_GAIN, {5'd0, MIN_MULT_Q8_DEF, B_GL_Q8_DEF, B_SH_Q8_DEF});

            // Test 9: Custom CUE_THRESH override (glare=255, shadow=0, edge=255 => 0 flags on smoke_64x64!)
            axil_write(CSR_CUE_THRESH, 32'h00FF_00FF);
            axil_write(CSR_CTRL, 32'h0000_0010);
            repeat (4) @(posedge clk);
            axil_write(CSR_FRAME_DIM, {16'(IMG_H_TB), 16'(IMG_W_TB)});
            axil_write(CSR_CTRL, {28'd0, 1'b1, MODE_BYPASS, 1'b1});
            begin
                automatic int s = 0, r = 0, ferr = 0;
                fork
                    begin
                        while (s < IMG_W_TB * IMG_H_TB) begin
                            s_tvalid <= 1'b1; s_tdata <= stim_mem[s];
                            s_tuser <= (s == 0); s_tlast <= ((s % IMG_W_TB) == (IMG_W_TB - 1));
                            do @(posedge clk); while (!s_tready);
                            s++;
                        end
                        s_tvalid <= 1'b0; s_tuser <= 1'b0; s_tlast <= 1'b0;
                    end
                    begin
                        m_tready <= 1'b1;
                        while (r < IMG_W_TB * IMG_H_TB) begin
                            @(posedge clk);
                            if (m_tvalid && m_tready) begin
                                if (m_tdata[35:32] !== 4'h0) ferr++;
                                r++;
                            end
                        end
                    end
                join
                if (ferr == 0) $display("[PASS] Custom CSR CUE_THRESH override verified (0 flags across 4096 px)");
                else begin $display("[FAIL] Custom CSR CUE_THRESH had %0d flagged px", ferr); total_errors += ferr; end
            end
            axil_write(CSR_CUE_THRESH, {8'd0, EDGE_THRESH_DEF, SHADOW_THRESH_DEF, GLARE_THRESH_DEF});

            // Test 10: Positive STATUS[2] overflow_sticky fault injection + soft_reset clear
            axil_write(CSR_W_LOAD_ADDR, 32'd2888);
            axil_write(CSR_W_LOAD_DATA, 32'h7FFF_FFFF); // > 24b signed max -> must trigger overflow_sticky!
            axil_write(CSR_CTRL, 32'h0000_0010);
            repeat (4) @(posedge clk);
            axil_write(CSR_FRAME_DIM, {16'(ODD_H), 16'(ODD_W)});
            axil_write(CSR_REF_LOG_D_EXT, 32'(ODD_REF_EXT & 32'hFFFF));
            axil_write(CSR_CTRL, {28'd0, 1'b1, MODE_CNN, 1'b1});
            begin
                automatic int s = 0;
                automatic bit done = 0;
                fork
                    begin
                        while (s < ODD_W * ODD_H && !done) begin
                            s_tvalid <= 1'b1; s_tdata <= odd_in_m[s];
                            s_tuser <= (s == 0); s_tlast <= ((s % ODD_W) == (ODD_W - 1));
                            do @(posedge clk); while (!s_tready);
                            s++;
                        end
                        s_tvalid <= 1'b0; s_tuser <= 1'b0; s_tlast <= 1'b0;
                    end
                    begin
                        m_tready <= 1'b1;
                        while (!done) begin
                            @(posedge clk);
                            if (m_tvalid && m_tready) done = 1;
                        end
                    end
                join
                axil_read(CSR_STATUS, rd_val);
                if (rd_val[2] !== 1'b1) begin
                    $display("[FAIL] overflow_sticky fault injection did not assert STATUS[2]: %h", rd_val);
                    total_errors++;
                end
                axil_write(CSR_CTRL, 32'h0000_0010);
                repeat (4) @(posedge clk);
                axil_read(CSR_STATUS, rd_val);
                if (rd_val[2] !== 1'b0) begin
                    $display("[FAIL] soft_reset did not clear overflow_sticky: %h", rd_val);
                    total_errors++;
                end else $display("[PASS] STATUS[2] overflow_sticky fault-inject (1) & soft_reset clear (0) OK");
            end

            // Test 11: Full 2,889-param runtime CSR reload (exercises ALL weight & bias addr ranges 0..2888!)
            begin
                logic signed [7:0]  tmp_w0[0:431], tmp_w1[0:511];
                logic signed [7:0]  tmp_c0d[0:143], tmp_c0p[0:255];
                logic signed [7:0]  tmp_c1d[0:143], tmp_c1p[0:255];
                logic signed [7:0]  tmp_c2d[0:143], tmp_c2p[0:255];
                logic signed [7:0]  tmp_c3d[0:143], tmp_c3p[0:255];
                logic signed [7:0]  tmp_fu[0:175], tmp_hd[0:7];
                logic signed [31:0] tmp_b0[0:7], tmp_b1[0:15];
                logic signed [31:0] tmp_bc0d[0:15], tmp_bc0p[0:15];
                logic signed [31:0] tmp_bc1d[0:15], tmp_bc1p[0:15];
                logic signed [31:0] tmp_bc2d[0:15], tmp_bc2p[0:15];
                logic signed [31:0] tmp_bc3d[0:15], tmp_bc3p[0:15];
                logic signed [31:0] tmp_bfu[0:7], tmp_bhd[0:0];

                $readmemh("../hw_golden/weights_mem/stem_conv_w.mem",            tmp_w0);
                $readmemh("../hw_golden/weights_mem/down_conv_w.mem",            tmp_w1);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_0_dw_conv_w.mem", tmp_c0d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_0_pw_conv_w.mem", tmp_c0p);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_1_dw_conv_w.mem", tmp_c1d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_1_pw_conv_w.mem", tmp_c1p);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_2_dw_conv_w.mem", tmp_c2d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_2_pw_conv_w.mem", tmp_c2p);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_3_dw_conv_w.mem", tmp_c3d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_3_pw_conv_w.mem", tmp_c3p);
                $readmemh("../hw_golden/weights_mem/fuse_conv_w.mem",            tmp_fu);
                $readmemh("../hw_golden/weights_mem/conf_head_w.mem",            tmp_hd);
                $readmemh("../hw_golden/weights_mem/stem_conv_b.mem",            tmp_b0);
                $readmemh("../hw_golden/weights_mem/down_conv_b.mem",            tmp_b1);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_0_dw_conv_b.mem", tmp_bc0d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_0_pw_conv_b.mem", tmp_bc0p);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_1_dw_conv_b.mem", tmp_bc1d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_1_pw_conv_b.mem", tmp_bc1p);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_2_dw_conv_b.mem", tmp_bc2d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_2_pw_conv_b.mem", tmp_bc2p);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_3_dw_conv_b.mem", tmp_bc3d);
                $readmemh("../hw_golden/weights_mem/ctx_blocks_3_pw_conv_b.mem", tmp_bc3p);
                $readmemh("../hw_golden/weights_mem/fuse_conv_b.mem",            tmp_bfu);
                $readmemh("../hw_golden/weights_mem/conf_head_b.mem",            tmp_bhd);

                // First zero addr=0 and addr=2888 so reload genuinely restores weights + biases
                axil_write(CSR_W_LOAD_ADDR, 32'd0);    axil_write(CSR_W_LOAD_DATA, 32'd0);
                axil_write(CSR_W_LOAD_ADDR, 32'd2888); axil_write(CSR_W_LOAD_DATA, 32'd0);

                // Stream all 2,889 params consecutively with auto-increment
                axil_write(CSR_W_LOAD_ADDR, 32'd0);
                for (int i = 0; i < 432; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_w0[i]});
                for (int i = 0; i < 512; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_w1[i]});
                for (int i = 0; i < 144; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c0d[i]});
                for (int i = 0; i < 256; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c0p[i]});
                for (int i = 0; i < 144; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c1d[i]});
                for (int i = 0; i < 256; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c1p[i]});
                for (int i = 0; i < 144; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c2d[i]});
                for (int i = 0; i < 256; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c2p[i]});
                for (int i = 0; i < 144; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c3d[i]});
                for (int i = 0; i < 256; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_c3p[i]});
                for (int i = 0; i < 176; i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_fu[i]});
                for (int i = 0; i < 8;   i++) axil_write(CSR_W_LOAD_DATA, {24'd0, tmp_hd[i]});
                for (int i = 0; i < 8;   i++) axil_write(CSR_W_LOAD_DATA, tmp_b0[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_b1[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc0d[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc0p[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc1d[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc1p[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc2d[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc2p[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc3d[i]);
                for (int i = 0; i < 16;  i++) axil_write(CSR_W_LOAD_DATA, tmp_bc3p[i]);
                for (int i = 0; i < 8;   i++) axil_write(CSR_W_LOAD_DATA, tmp_bfu[i]);
                axil_write(CSR_W_LOAD_DATA, tmp_bhd[0]);
                axil_read(CSR_W_LOAD_ADDR, rd_val);
                if (rd_val !== 32'd2889) begin
                    $display("[FAIL] W_LOAD_ADDR after 2889 writes: %0d", rd_val);
                    total_errors++;
                end
            end
            run_frame_check("Mode2_Full2889_CSR_Reload", MODE_CNN, ODD_W, ODD_H, ODD_REF_EXT, 1'b1, 1'b1, 1'b1, 3, 1'b0, 1'b1, err_cnt, lat, tot);
        end

        total_errors += proto_errors;
        $display("[INFO] Protocol checker errors: %0d | Peak skip_fifo: %0d (%.2f rows @ W=%0d) | EXTRA_BANKS=%0d INCL_DEPTH=%0d",
                 proto_errors, skip_peak, real'(skip_peak)/real'(IMG_W_TB), IMG_W_TB, EXTRA_BANKS_TB, INCLUDE_DEPTH_TB);
        $display("======================================================================");
        if (total_errors == 0)
            $display("[OVERALL PASS] tb_glare_shadow_top: 0 ERRORS (BIT-EXACT + PROTOCOL CLEAN)");
        else
            $display("[OVERALL FAIL] tb_glare_shadow_top: %0d TOTAL ERRORS", total_errors);
        $display("======================================================================");
        $finish;
    end

endmodule
