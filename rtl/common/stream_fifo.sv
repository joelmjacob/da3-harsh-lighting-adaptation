// ============================================================================
// File        : stream_fifo.sv
// Description : Parameterized synchronous FWFT (first-word fall-through) FIFO.
//               Vendor-agnostic BRAM/LUTRAM-inferable memory for elasticity,
//               skip-connection alignment, and sideband synchronization.
//               Uses power-of-2 depth for wrap-around address efficiency.
// ============================================================================

module stream_fifo #(
    parameter int DATA_W = 36,
    parameter int DEPTH  = 16
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              s_clear,
    input  logic              s_valid,
    output logic              s_ready,
    input  logic [DATA_W-1:0] s_data,
    output logic              m_valid,
    input  logic              m_ready,
    output logic [DATA_W-1:0] m_data,
    output logic [$clog2(DEPTH+1)-1:0] count
);

    localparam int ADDR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH);

    logic [DATA_W-1:0] mem [0:DEPTH-1];
    logic [ADDR_W-1:0] wr_ptr;
    logic [ADDR_W-1:0] rd_ptr;
    logic [$clog2(DEPTH+1)-1:0] cnt;

    logic do_wr, do_rd;

    assign s_ready = (cnt < DEPTH);
    assign m_valid = (cnt != '0);
    assign m_data  = mem[rd_ptr];
    assign count   = cnt;

    assign do_wr = s_valid && s_ready;
    assign do_rd = m_valid && m_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
            cnt    <= '0;
        end else if (s_clear) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
            cnt    <= '0;
        end else begin
            if (do_wr) begin
                mem[wr_ptr] <= s_data;
                if (wr_ptr == DEPTH - 1)
                    wr_ptr <= '0;
                else
                    wr_ptr <= wr_ptr + 1'b1;
            end
            if (do_rd) begin
                if (rd_ptr == DEPTH - 1)
                    rd_ptr <= '0;
                else
                    rd_ptr <= rd_ptr + 1'b1;
            end
            case ({do_wr, do_rd})
                2'b10: cnt <= cnt + 1'b1;
                2'b01: cnt <= cnt - 1'b1;
                default: cnt <= cnt;
            endcase
        end
    end

endmodule
