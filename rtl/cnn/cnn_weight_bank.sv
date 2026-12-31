// ============================================================================
// File        : cnn_weight_bank.sv
// Description : Unified runtime-loadable weight & bias memory bank for Track A-2
//               conf_only (2,728 INT8 weights + 161 INT32 biases = 2,889 params).
//               - Loads initial defaults via $readmemh from W_MEM_DIR.
//               - Runtime writable via AXI4-Lite CSRs (0x1C / 0x20):
//                   addr 0..2727    : INT8 weights (low byte of wr_data)
//                   addr 2728..2888 : INT32 biases
//               - Uses 100% packed vector ports (zero vlog-13314 warnings,
//                 maximum portability across Quartus/Vivado/Verilator/Yosys).
// ============================================================================

module cnn_weight_bank #(
    parameter string W_MEM_DIR = "../hw_golden/weights_mem"
) (
    input  logic        clk,
    // Runtime CSR loader port
    input  logic        wr_en,
    input  logic [11:0] wr_addr,
    input  logic [31:0] wr_data,
    // stem: 54 x 8b weights packed + 1 bias
    input  logic [2:0]  stem_oc,
    output logic [54*8-1:0]     stem_w_bus,
    output logic signed [31:0]  stem_b,
    // down: 16 x 8b weights packed + 1 bias
    input  logic [3:0]  down_oc,
    input  logic        down_ky,
    output logic [16*8-1:0]     down_w_bus,
    output logic signed [31:0]  down_b,
    // ctx0..3 DW: packed 4 x 4b channel selectors, 9 x 8b weights packed per block
    input  logic [15:0]         ctx_dw_ch_bus,
    output logic [9*8-1:0]      ctx0_dw_w_bus, output logic signed [31:0] ctx0_dw_b,
    output logic [9*8-1:0]      ctx1_dw_w_bus, output logic signed [31:0] ctx1_dw_b,
    output logic [9*8-1:0]      ctx2_dw_w_bus, output logic signed [31:0] ctx2_dw_b,
    output logic [9*8-1:0]      ctx3_dw_w_bus, output logic signed [31:0] ctx3_dw_b,
    // ctx0..3 PW: packed 4 x 4b oc selectors + 4b half selectors, 8 x 8b weights packed per block
    input  logic [15:0]         ctx_pw_oc_bus,
    input  logic [3:0]          ctx_pw_half_bus,
    output logic [8*8-1:0]      ctx0_pw_w_bus, output logic signed [31:0] ctx0_pw_b,
    output logic [8*8-1:0]      ctx1_pw_w_bus, output logic signed [31:0] ctx1_pw_b,
    output logic [8*8-1:0]      ctx2_pw_w_bus, output logic signed [31:0] ctx2_pw_b,
    output logic [8*8-1:0]      ctx3_pw_w_bus, output logic signed [31:0] ctx3_pw_b,
    // fuse: 22 x 8b weights packed + 1 bias
    input  logic [2:0]  fuse_oc,
    output logic [22*8-1:0]     fuse_w_bus,
    output logic signed [31:0]  fuse_b,
    // conf_head: 1 weight + 1 bias
    input  logic [2:0]  head_ic,
    output logic signed [7:0]   head_w,
    output logic signed [31:0]  head_b
);

    logic signed [7:0]  w_stem    [0:431];
    logic signed [31:0] b_stem    [0:7];
    logic signed [7:0]  w_down    [0:511];
    logic signed [31:0] b_down    [0:15];
    logic signed [7:0]  w_ctx0_dw [0:143];
    logic signed [31:0] b_ctx0_dw [0:15];
    logic signed [7:0]  w_ctx0_pw [0:255];
    logic signed [31:0] b_ctx0_pw [0:15];
    logic signed [7:0]  w_ctx1_dw [0:143];
    logic signed [31:0] b_ctx1_dw [0:15];
    logic signed [7:0]  w_ctx1_pw [0:255];
    logic signed [31:0] b_ctx1_pw [0:15];
    logic signed [7:0]  w_ctx2_dw [0:143];
    logic signed [31:0] b_ctx2_dw [0:15];
    logic signed [7:0]  w_ctx2_pw [0:255];
    logic signed [31:0] b_ctx2_pw [0:15];
    logic signed [7:0]  w_ctx3_dw [0:143];
    logic signed [31:0] b_ctx3_dw [0:15];
    logic signed [7:0]  w_ctx3_pw [0:255];
    logic signed [31:0] b_ctx3_pw [0:15];
    logic signed [7:0]  w_fuse    [0:175];
    logic signed [31:0] b_fuse    [0:7];
    logic signed [7:0]  w_head    [0:7];
    logic signed [31:0] b_head    [0:0];

    initial begin
        $readmemh({W_MEM_DIR, "/stem_conv_w.mem"},             w_stem);
        $readmemh({W_MEM_DIR, "/stem_conv_b.mem"},             b_stem);
        $readmemh({W_MEM_DIR, "/down_conv_w.mem"},             w_down);
        $readmemh({W_MEM_DIR, "/down_conv_b.mem"},             b_down);
        $readmemh({W_MEM_DIR, "/ctx_blocks_0_dw_conv_w.mem"},  w_ctx0_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_0_dw_conv_b.mem"},  b_ctx0_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_0_pw_conv_w.mem"},  w_ctx0_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_0_pw_conv_b.mem"},  b_ctx0_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_1_dw_conv_w.mem"},  w_ctx1_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_1_dw_conv_b.mem"},  b_ctx1_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_1_pw_conv_w.mem"},  w_ctx1_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_1_pw_conv_b.mem"},  b_ctx1_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_2_dw_conv_w.mem"},  w_ctx2_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_2_dw_conv_b.mem"},  b_ctx2_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_2_pw_conv_w.mem"},  w_ctx2_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_2_pw_conv_b.mem"},  b_ctx2_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_3_dw_conv_w.mem"},  w_ctx3_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_3_dw_conv_b.mem"},  b_ctx3_dw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_3_pw_conv_w.mem"},  w_ctx3_pw);
        $readmemh({W_MEM_DIR, "/ctx_blocks_3_pw_conv_b.mem"},  b_ctx3_pw);
        $readmemh({W_MEM_DIR, "/fuse_conv_w.mem"},             w_fuse);
        $readmemh({W_MEM_DIR, "/fuse_conv_b.mem"},             b_fuse);
        $readmemh({W_MEM_DIR, "/conf_head_w.mem"},             w_head);
        $readmemh({W_MEM_DIR, "/conf_head_b.mem"},             b_head);
    end

    always_ff @(posedge clk) begin
        if (wr_en) begin
            if      (wr_addr < 12'd432)  w_stem[wr_addr]                <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd944)  w_down[wr_addr - 12'd432]      <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd1088) w_ctx0_dw[wr_addr - 12'd944]   <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd1344) w_ctx0_pw[wr_addr - 12'd1088]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd1488) w_ctx1_dw[wr_addr - 12'd1344]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd1744) w_ctx1_pw[wr_addr - 12'd1488]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd1888) w_ctx2_dw[wr_addr - 12'd1744]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd2144) w_ctx2_pw[wr_addr - 12'd1888]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd2288) w_ctx3_dw[wr_addr - 12'd2144]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd2544) w_ctx3_pw[wr_addr - 12'd2288]  <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd2720) w_fuse[wr_addr - 12'd2544]     <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd2728) w_head[wr_addr - 12'd2720]     <= $signed(wr_data[7:0]);
            else if (wr_addr < 12'd2736) b_stem[wr_addr - 12'd2728]     <= $signed(wr_data);
            else if (wr_addr < 12'd2752) b_down[wr_addr - 12'd2736]     <= $signed(wr_data);
            else if (wr_addr < 12'd2768) b_ctx0_dw[wr_addr - 12'd2752]  <= $signed(wr_data);
            else if (wr_addr < 12'd2784) b_ctx0_pw[wr_addr - 12'd2768]  <= $signed(wr_data);
            else if (wr_addr < 12'd2800) b_ctx1_dw[wr_addr - 12'd2784]  <= $signed(wr_data);
            else if (wr_addr < 12'd2816) b_ctx1_pw[wr_addr - 12'd2800]  <= $signed(wr_data);
            else if (wr_addr < 12'd2832) b_ctx2_dw[wr_addr - 12'd2816]  <= $signed(wr_data);
            else if (wr_addr < 12'd2848) b_ctx2_pw[wr_addr - 12'd2832]  <= $signed(wr_data);
            else if (wr_addr < 12'd2864) b_ctx3_dw[wr_addr - 12'd2848]  <= $signed(wr_data);
            else if (wr_addr < 12'd2880) b_ctx3_pw[wr_addr - 12'd2864]  <= $signed(wr_data);
            else if (wr_addr < 12'd2888) b_fuse[wr_addr - 12'd2880]     <= $signed(wr_data);
            else if (wr_addr == 12'd2888) b_head[0]                     <= $signed(wr_data);
        end
    end

    always_comb begin
        for (int ic = 0; ic < 6; ic++) begin
            for (int k = 0; k < 9; k++) begin
                stem_w_bus[(ic*9 + k)*8 +: 8] = w_stem[int'(stem_oc)*54 + ic*9 + k];
            end
        end
        stem_b = b_stem[stem_oc];

        for (int ic = 0; ic < 8; ic++) begin
            for (int kx = 0; kx < 2; kx++) begin
                down_w_bus[(ic*2 + kx)*8 +: 8] = w_down[int'(down_oc)*32 + ic*4 + int'(down_ky)*2 + kx];
            end
        end
        down_b = b_down[down_oc];

        for (int k = 0; k < 9; k++) begin
            ctx0_dw_w_bus[k*8 +: 8] = w_ctx0_dw[int'(ctx_dw_ch_bus[3:0])*9 + k];
            ctx1_dw_w_bus[k*8 +: 8] = w_ctx1_dw[int'(ctx_dw_ch_bus[7:4])*9 + k];
            ctx2_dw_w_bus[k*8 +: 8] = w_ctx2_dw[int'(ctx_dw_ch_bus[11:8])*9 + k];
            ctx3_dw_w_bus[k*8 +: 8] = w_ctx3_dw[int'(ctx_dw_ch_bus[15:12])*9 + k];
        end
        ctx0_dw_b = b_ctx0_dw[ctx_dw_ch_bus[3:0]];
        ctx1_dw_b = b_ctx1_dw[ctx_dw_ch_bus[7:4]];
        ctx2_dw_b = b_ctx2_dw[ctx_dw_ch_bus[11:8]];
        ctx3_dw_b = b_ctx3_dw[ctx_dw_ch_bus[15:12]];

        for (int j = 0; j < 8; j++) begin
            ctx0_pw_w_bus[j*8 +: 8] = w_ctx0_pw[int'(ctx_pw_oc_bus[3:0])*16   + int'(ctx_pw_half_bus[0])*8 + j];
            ctx1_pw_w_bus[j*8 +: 8] = w_ctx1_pw[int'(ctx_pw_oc_bus[7:4])*16   + int'(ctx_pw_half_bus[1])*8 + j];
            ctx2_pw_w_bus[j*8 +: 8] = w_ctx2_pw[int'(ctx_pw_oc_bus[11:8])*16  + int'(ctx_pw_half_bus[2])*8 + j];
            ctx3_pw_w_bus[j*8 +: 8] = w_ctx3_pw[int'(ctx_pw_oc_bus[15:12])*16 + int'(ctx_pw_half_bus[3])*8 + j];
        end
        ctx0_pw_b = b_ctx0_pw[ctx_pw_oc_bus[3:0]];
        ctx1_pw_b = b_ctx1_pw[ctx_pw_oc_bus[7:4]];
        ctx2_pw_b = b_ctx2_pw[ctx_pw_oc_bus[11:8]];
        ctx3_pw_b = b_ctx3_pw[ctx_pw_oc_bus[15:12]];

        for (int ic = 0; ic < 22; ic++) begin
            fuse_w_bus[ic*8 +: 8] = w_fuse[int'(fuse_oc)*22 + ic];
        end
        fuse_b = b_fuse[fuse_oc];

        head_w = w_head[head_ic];
        head_b = b_head[0];
    end

endmodule
