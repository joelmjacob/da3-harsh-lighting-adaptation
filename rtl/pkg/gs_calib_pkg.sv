// ============================================================================
// File        : gs_calib_pkg.sv
// Project     : DA3 Harsh-Lighting Confidence Calibration Hardware IP
// Description : Shared parameters, fixed-point constants, Q-formats, CSR map,
//               and layer geometry matching hw_golden/config.json (W8A12_Q4.8).
// Standards   : Synthesizable IEEE 1800-2012 SystemVerilog (vendor-agnostic;
//               verified with ModelSim Intel FPGA Starter Edition 2020.1).
// ============================================================================

package gs_calib_pkg;

    // ------------------------------------------------------------------------
    // Global Geometry & Datapath Widths (override at top-level instantiation)
    // ------------------------------------------------------------------------
    localparam int H_MAX_DEF        = 504;
    localparam int W_MAX_DEF        = 504;
    localparam int W2_MAX_DEF       = W_MAX_DEF / 2;   // 252

    localparam int ACT_W            = 12;              // INT12 signed Q4.8
    localparam int ACT_FB           = 8;
    localparam int WGT_W            = 8;               // INT8 signed
    localparam int BIAS_W           = 32;              // INT32 signed aligned to (ACT_FB + w_fb)
    localparam int ACC_W            = 24;              // INT24 signed (measured peak 479,206 -> 20b min)
    localparam int CLOGIT_W         = 13;              // INT13 signed Q3.10 clamped [-2560, +1024]
    localparam int CLOGIT_FB        = 10;
    localparam int EXP_W            = 16;              // UQ4.12 (values 336..18357)
    localparam int EXP_FB           = 12;

    // Stream formats
    localparam int DEPTH_W          = 16;              // UQ7.9
    localparam int CONF_W           = 16;              // UQ6.10
    localparam int FLAGS_W          = 4;               // {clamp, edge, shadow, glare}
    localparam int RGB_W            = 24;              // {R[7:0], G[7:0], B[7:0]}
    localparam int IN_PAY_W         = RGB_W + DEPTH_W + CONF_W;     // 56 bits
    localparam int OUT_PAY_W        = FLAGS_W + DEPTH_W + CONF_W;   // 36 bits

    // Channel counts
    localparam int C_IN             = 6;               // [log_d_rel, log1p_c, Y, glare, shadow, grad]
    localparam int C_HI             = 8;
    localparam int C_LO             = 16;
    localparam int C_FUSE_IN        = C_IN + C_LO;     // 22

    // Fixed-point bounds
    localparam logic signed [ACT_W-1:0]    ACT_LO       = -12'sd2048;
    localparam logic signed [ACT_W-1:0]    ACT_HI       =  12'sd2047;
    localparam logic signed [ACT_W-1:0]    RELU6_LO     =  12'sd0;
    localparam logic signed [ACT_W-1:0]    RELU6_HI     =  12'sd1536; // 6.0 * 256
    localparam logic signed [ACT_W-1:0]    X0_LO        = -12'sd1280; // -5.0 * 256
    localparam logic signed [ACT_W-1:0]    X0_HI        =  12'sd1280; // +5.0 * 256
    localparam logic signed [CLOGIT_W-1:0] CLOGIT_LO    = -13'sd2560; // -2.5 * 1024
    localparam logic signed [CLOGIT_W-1:0] CLOGIT_HI    =  13'sd1024; // +1.0 * 1024

    // Natural-log LUT & hist64 constants (Q4.8)
    localparam int LN2_Q8           = 177;             // round(ln(2) * 256)
    localparam int HIST_BINS        = 64;
    localparam int HIST_BIN_SHIFT   = ACT_FB - 3;      // 5 (bin_w = 0.125 = 2^-3)
    localparam logic signed [15:0] HIST_LO_Q8 = -16'sd768;  // -3.0 * 256
    localparam logic signed [15:0] HIST_HI_Q8 =  16'sd1279; //  5.0 * 256 - 1

    // Cue extraction default constants (matching fixed_point.py)
    localparam logic [7:0]  GLARE_THRESH_DEF = 8'd209;
    localparam logic [7:0]  SHADOW_THRESH_DEF= 8'd46;
    localparam logic [7:0]  EDGE_THRESH_DEF  = 8'd64;
    localparam logic [11:0] GLARE_SCALE_Q8   = 12'd1713; // round(65536 / (0.15*255))
    localparam logic [11:0] SHADOW_SCALE_Q8  = 12'd1606; // round(65536 / (0.16*255))

    // Mode 1 analytic defaults
    localparam logic [8:0]  B_SH_Q8_DEF      = 9'd141;   // 0.55 * 256
    localparam logic [8:0]  B_GL_Q8_DEF      = 9'd115;   // 0.45 * 256
    localparam logic [8:0]  MIN_MULT_Q8_DEF  = 9'd64;    // 0.25 * 256

    // Exact causal Mode 2 row latency for x6 / sideband alignment (stem=1+down=1+ctx=26+up=2)
    // Note: actual alignment is enforced dynamically by tagged ready/valid FIFOs;
    // SIDEBAND_DEPTH_ROWS gives worst-case buffering capacity at W_MAX.
    localparam int SKIP_ROWS_HI     = 30;
    localparam int SKIP_ROWS_SAFE   = 32;              // +2 rows margin for flush overlap

    // Operating modes (CSR 0x00 CTRL[2:1])
    localparam logic [1:0] MODE_BYPASS   = 2'd0;
    localparam logic [1:0] MODE_ANALYTIC = 2'd1;
    localparam logic [1:0] MODE_CNN      = 2'd2;

    // AXI4-Lite CSR Byte Offsets
    localparam logic [7:0] CSR_CTRL          = 8'h00;
    localparam logic [7:0] CSR_STATUS        = 8'h04;
    localparam logic [7:0] CSR_FRAME_DIM     = 8'h08;
    localparam logic [7:0] CSR_CUE_THRESH    = 8'h0C;
    localparam logic [7:0] CSR_ANALYTIC_GAIN = 8'h10;
    localparam logic [7:0] CSR_REF_LOG_D_EXT = 8'h14;
    localparam logic [7:0] CSR_REF_LOG_D_OBS = 8'h18;
    localparam logic [7:0] CSR_W_LOAD_ADDR   = 8'h1C;
    localparam logic [7:0] CSR_W_LOAD_DATA   = 8'h20;

    // Per-layer exact right-shifts: rshift = (ACT_FB + w_fb) - out_fb
    localparam int RS_STEM      = 6;
    localparam int RS_DOWN      = 7;
    localparam int RS_CTX0_DW   = 5;
    localparam int RS_CTX0_PW   = 6;
    localparam int RS_CTX1_DW   = 6;
    localparam int RS_CTX1_PW   = 7;
    localparam int RS_CTX2_DW   = 6;
    localparam int RS_CTX2_PW   = 7;
    localparam int RS_CTX3_DW   = 7;
    localparam int RS_CTX3_PW   = 6;
    localparam int RS_FUSE      = 8;
    localparam int RS_CONF_HEAD = 9;

    // Flattened weight/bias bank layout for runtime CSR loader (0x1C / 0x20)
    // Word addresses 0..2727: INT8 weights (stored in lower 8 bits of 32b CSR word)
    // Word addresses 2728..2888: INT32 biases
    localparam int N_W_STEM     = 8 * 6 * 3 * 3;   // 432
    localparam int N_W_DOWN     = 16 * 8 * 2 * 2;  // 512
    localparam int N_W_CTX_DW   = 16 * 9;          // 144 (x4 = 576)
    localparam int N_W_CTX_PW   = 16 * 16;         // 256 (x4 = 1024)
    localparam int N_W_FUSE     = 8 * 22;          // 176
    localparam int N_W_HEAD     = 1 * 8;           // 8
    localparam int TOTAL_W      = 2728;
    localparam int TOTAL_B      = 161;
    localparam int TOTAL_PARAMS = TOTAL_W + TOTAL_B; // 2889

    // Helper: signed round-half-up arithmetic right-shift + saturate (exact match to fixed_point.py)
    function automatic logic signed [ACC_W-1:0] rshift_round_sat_fn(
        input logic signed [ACC_W-1:0] x,
        input int                      shift,
        input logic signed [ACC_W-1:0] lo,
        input logic signed [ACC_W-1:0] hi
    );
        logic signed [ACC_W:0]   x_ext;
        logic signed [ACC_W:0]   shifted;
        logic signed [ACC_W:0]   half_val;
        begin
            x_ext = {x[ACC_W-1], x};
            if (shift > 0) begin
                half_val = (ACC_W+1)'(1) <<< (shift - 1);
                shifted  = (x_ext + half_val) >>> shift;
            end else begin
                shifted  = x_ext;
            end
            if (shifted < $signed({lo[ACC_W-1], lo}))
                rshift_round_sat_fn = lo;
            else if (shifted > $signed({hi[ACC_W-1], hi}))
                rshift_round_sat_fn = hi;
            else
                rshift_round_sat_fn = shifted[ACC_W-1:0];
        end
    endfunction

endpackage : gs_calib_pkg
