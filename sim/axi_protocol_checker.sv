// ============================================================================
// File        : axi_protocol_checker.sv
// Description : Verification-only protocol monitor (compatible with ModelSim
//               Intel FPGA Starter Edition 2020.1 — uses procedural checks,
//               zero license-gated SVA covergroups). Checks:
//                 1) AXI4-Stream valid/data/last/user stability under !tready
//                 2) AXI4-Stream X/Z absence on active signals
//                 3) AXI4-Lite BRESP/RRESP == OKAY & BVALID/RVALID stability
//                 4) AXI4-Lite X/Z absence on handshake/response lines
// ============================================================================

module axi_protocol_checker #(
    parameter int S_DATA_W = 56,
    parameter int M_DATA_W = 36
) (
    input  logic                clk,
    input  logic                rst_n,
    // AXI4-Lite monitor
    input  logic                awvalid,
    input  logic                awready,
    input  logic                wvalid,
    input  logic                wready,
    input  logic [1:0]          bresp,
    input  logic                bvalid,
    input  logic                bready,
    input  logic                arvalid,
    input  logic                arready,
    input  logic [31:0]         rdata,
    input  logic [1:0]          rresp,
    input  logic                rvalid,
    input  logic                rready,
    // AXI4-Stream Slave monitor
    input  logic                s_tvalid,
    input  logic                s_tready,
    input  logic [S_DATA_W-1:0] s_tdata,
    input  logic                s_tlast,
    input  logic                s_tuser,
    // AXI4-Stream Master monitor
    input  logic                m_tvalid,
    input  logic                m_tready,
    input  logic [M_DATA_W-1:0] m_tdata,
    input  logic                m_tlast,
    input  logic                m_tuser,
    // Running error count
    output int                  proto_errors
);

    logic                prev_s_stall, prev_m_stall, prev_b_stall, prev_r_stall;
    logic [S_DATA_W-1:0] prev_s_tdata;
    logic                prev_s_tlast, prev_s_tuser;
    logic [M_DATA_W-1:0] prev_m_tdata;
    logic                prev_m_tlast, prev_m_tuser;
    logic [31:0]         prev_rdata;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            prev_s_stall <= 1'b0;
            prev_m_stall <= 1'b0;
            prev_b_stall <= 1'b0;
            prev_r_stall <= 1'b0;
            proto_errors <= 0;
        end else begin
            // 1. AXI4-Stream Slave stability & X/Z checks
            if (^s_tvalid === 1'bx || ^s_tready === 1'bx) begin
                $display("[PROTO_ERR] t=%0t AXI-S slave X/Z on valid/ready (%b/%b)", $time, s_tvalid, s_tready);
                proto_errors <= proto_errors + 1;
            end
            if (s_tvalid && (^s_tdata === 1'bx || ^s_tlast === 1'bx || ^s_tuser === 1'bx)) begin
                $display("[PROTO_ERR] t=%0t AXI-S slave X/Z on payload while tvalid=1", $time);
                proto_errors <= proto_errors + 1;
            end
            if (prev_s_stall) begin
                if (!s_tvalid || s_tdata !== prev_s_tdata || s_tlast !== prev_s_tlast || s_tuser !== prev_s_tuser) begin
                    $display("[PROTO_ERR] t=%0t AXI-S slave payload/valid changed while stalled!", $time);
                    proto_errors <= proto_errors + 1;
                end
            end
            prev_s_stall <= (s_tvalid && !s_tready);
            prev_s_tdata <= s_tdata;
            prev_s_tlast <= s_tlast;
            prev_s_tuser <= s_tuser;

            // 2. AXI4-Stream Master stability & X/Z checks
            if (^m_tvalid === 1'bx || ^m_tready === 1'bx) begin
                $display("[PROTO_ERR] t=%0t AXI-S master X/Z on valid/ready (%b/%b)", $time, m_tvalid, m_tready);
                proto_errors <= proto_errors + 1;
            end
            if (m_tvalid && (^m_tdata === 1'bx || ^m_tlast === 1'bx || ^m_tuser === 1'bx)) begin
                $display("[PROTO_ERR] t=%0t AXI-S master X/Z on payload while tvalid=1", $time);
                proto_errors <= proto_errors + 1;
            end
            if (prev_m_stall) begin
                if (!m_tvalid || m_tdata !== prev_m_tdata || m_tlast !== prev_m_tlast || m_tuser !== prev_m_tuser) begin
                    $display("[PROTO_ERR] t=%0t AXI-S master payload/valid changed while stalled!", $time);
                    proto_errors <= proto_errors + 1;
                end
            end
            prev_m_stall <= (m_tvalid && !m_tready);
            prev_m_tdata <= m_tdata;
            prev_m_tlast <= m_tlast;
            prev_m_tuser <= m_tuser;

            // 3. AXI4-Lite checks
            if (^awready === 1'bx || ^wready === 1'bx || ^arready === 1'bx || ^bvalid === 1'bx || ^rvalid === 1'bx) begin
                $display("[PROTO_ERR] t=%0t AXI-L X/Z on ready/valid", $time);
                proto_errors <= proto_errors + 1;
            end
            if (bvalid && (bresp !== 2'b00)) begin
                $display("[PROTO_ERR] t=%0t AXI-L unexpected BRESP=%b", $time, bresp);
                proto_errors <= proto_errors + 1;
            end
            if (rvalid && (rresp !== 2'b00 || ^rdata === 1'bx)) begin
                $display("[PROTO_ERR] t=%0t AXI-L unexpected RRESP=%b or X/Z rdata=%h", $time, rresp, rdata);
                proto_errors <= proto_errors + 1;
            end
            if (prev_b_stall && !bvalid) begin
                $display("[PROTO_ERR] t=%0t AXI-L BVALID dropped while !BREADY", $time);
                proto_errors <= proto_errors + 1;
            end
            if (prev_r_stall && (!rvalid || rdata !== prev_rdata)) begin
                $display("[PROTO_ERR] t=%0t AXI-L RVALID/RDATA changed while !RREADY", $time);
                proto_errors <= proto_errors + 1;
            end
            prev_b_stall <= (bvalid && !bready);
            prev_r_stall <= (rvalid && !rready);
            prev_rdata   <= rdata;
        end
    end

endmodule
