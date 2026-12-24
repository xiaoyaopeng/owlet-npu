// Open-NPU RTL — Standard Dual-Port Synchronous SRAM Leaf Bank
// SPDX-License-Identifier: Apache-2.0
//
// Single physical 2-port synchronous SRAM sub-bank used by npu_sram_wide and
// npu_sram under `ifdef SYNTHESIS (4 x 128-bit sub-banks form one 512-bit wide SRAM).
//
// Port contract matches standard FPGA BRAM and foundry DP-SRAM compiler macros:
// each port has a single active-high enable (a_en / b_en) gating both read and
// write (read-first semantics on same-port write).
//
// Target platform selection (via `npu_defines.vh` / -D flags):
//   TARGET_FPGA_XILINX : Xilinx Block RAM inference hint (`ram_style = "block"`)
//   TARGET_FPGA_ALTERA : Altera/Intel Block RAM hint (`ramstyle = "no_rw_check"`,
//                        maps natively to M9K/M10K/M20K per device family)
//   TARGET_ASIC        : Vendor-neutral behavioral model with single-point
//                        foundry dual-port SRAM compiler macro replacement hook

`include "npu_defines.vh"

module npu_sram_dp_bank #(
    parameter DATA_W         = 32,
    parameter DEPTH          = 256,
    parameter ADDR_W         = $clog2(DEPTH),
    parameter BYTE_WE_B      = 1,
    parameter WORD_WE_A      = 0, // 1: Port A has per-32b-word write enable a_we[DATA_W/32-1:0]
    parameter PORT_A_WR_ONLY = 0, // 1: Port A write-only (no a_rdata read path)
    parameter PORT_B_RD_ONLY = 0, // 1: Port B read-only (with PORT_A_WR_ONLY=1 -> pure 1W1R SDP / 2P-RF)
    parameter AWE_W          = (WORD_WE_A != 0) ? (DATA_W / 32) : 1,
    parameter BWE_W          = (BYTE_WE_B != 0) ? (DATA_W / 8) : 1
)(
    input  wire              clk,

    // Port A: synchronous word write + synchronous read (gated by a_en)
    input  wire              a_en,
    input  wire [AWE_W-1:0]  a_we,
    input  wire [ADDR_W-1:0] a_addr,
    input  wire [DATA_W-1:0] a_wdata,
    output wire [DATA_W-1:0] a_rdata,

    // Port B: synchronous byte-masked (or word) write + synchronous read (gated by b_en)
    input  wire              b_en,
    input  wire [BWE_W-1:0]  b_bwe,
    input  wire [ADDR_W-1:0] b_addr,
    input  wire [DATA_W-1:0] b_wdata,
    output wire [DATA_W-1:0] b_rdata
);

/* verilator lint_off MULTIDRIVEN */
`ifdef TARGET_FPGA_XILINX
    (* ram_style = "block" *)
    reg [DATA_W-1:0] sub_mem [0:DEPTH-1];
`elsif TARGET_FPGA_ALTERA
    (* ramstyle = "no_rw_check" *)
    reg [DATA_W-1:0] sub_mem [0:DEPTH-1];
`else
    // TARGET_ASIC / generic: replace this array with a foundry dual-port SRAM
    // compiler macro matching (DEPTH x DATA_W, BYTE_WE_B) for tape-out.
    reg [DATA_W-1:0] sub_mem [0:DEPTH-1];
`endif
/* verilator lint_on MULTIDRIVEN */

    reg [DATA_W-1:0] r_qa;
    reg [DATA_W-1:0] r_qb;

    // synopsys translate_off
    integer si;
    initial begin
        r_qa = {DATA_W{1'b0}};
        r_qb = {DATA_W{1'b0}};
        for (si = 0; si < DEPTH; si = si + 1)
            sub_mem[si] = {DATA_W{1'b0}};
    end
    // synopsys translate_on

    generate
        if ((PORT_A_WR_ONLY != 0) && (PORT_B_RD_ONLY != 0)) begin : g_sdp_1w1r
            // Pure Simple Dual-Port (1W1R): Port A write-only, Port B read-only.
            // Maps to Xilinx RAMB36E1/18E1 SDP / ASIC 1R1W 2P-RF macro (~30% smaller than TDP).
            wire _unused_sdp_b = &{1'b0, b_bwe, b_wdata};
            if (WORD_WE_A != 0) begin : g_sdp_awe
                integer awi;
                always @(posedge clk) begin
                    if (a_en) begin
                        for (awi = 0; awi < AWE_W; awi = awi + 1) begin
                            if (a_we[awi])
                                sub_mem[a_addr][32*awi +: 32] <= a_wdata[32*awi +: 32];
                        end
                    end
                end
            end else begin : g_sdp_a1
                always @(posedge clk) begin
                    if (a_en && a_we[0])
                        sub_mem[a_addr] <= a_wdata;
                end
            end
            always @(posedge clk) begin
                if (b_en)
                    r_qb <= sub_mem[b_addr];
            end
            assign a_rdata = {DATA_W{1'b0}};
        end else if (PORT_A_WR_ONLY != 0) begin : g_pa_wo
            // Port A write-only (DMA load), Port B synchronous read + write.
            if (WORD_WE_A != 0) begin : g_pawo_awe
                integer awi;
                always @(posedge clk) begin
                    if (a_en) begin
                        for (awi = 0; awi < AWE_W; awi = awi + 1) begin
                            if (a_we[awi])
                                sub_mem[a_addr][32*awi +: 32] <= a_wdata[32*awi +: 32];
                        end
                    end
                end
            end else begin : g_pawo_a1
                always @(posedge clk) begin
                    if (a_en && a_we[0])
                        sub_mem[a_addr] <= a_wdata;
                end
            end
            if (BYTE_WE_B != 0) begin : g_pb_bwe
                integer bi;
                always @(posedge clk) begin
                    if (b_en) begin
                        for (bi = 0; bi < BWE_W; bi = bi + 1) begin
                            if (b_bwe[bi])
                                sub_mem[b_addr][8*bi +: 8] <= b_wdata[8*bi +: 8];
                        end
                        r_qb <= sub_mem[b_addr];
                    end
                end
            end else begin : g_pb_wwe
                always @(posedge clk) begin
                    if (b_en) begin
                        if (b_bwe[0])
                            sub_mem[b_addr] <= b_wdata;
                        r_qb <= sub_mem[b_addr];
                    end
                end
            end
            assign a_rdata = {DATA_W{1'b0}};
        end else if (BYTE_WE_B != 0) begin : g_byte_we_b
            // Two-process True Dual-Port READ_FIRST template with symmetric
            // byte-wide write enables (Vivado UG901 / Quartus / Yosys).
            wire [BWE_W-1:0] a_bwe;
            if (WORD_WE_A != 0) begin : g_tdp_abwe
                genvar gaw;
                for (gaw = 0; gaw < AWE_W; gaw = gaw + 1) begin : g_exp
                    assign a_bwe[4*gaw +: 4] = {4{a_we[gaw]}};
                end
            end else begin : g_tdp_a1
                assign a_bwe = {BWE_W{a_we[0]}};
            end
            integer ai, bi;

            always @(posedge clk) begin
                if (a_en) begin
                    for (ai = 0; ai < BWE_W; ai = ai + 1) begin
                        if (a_bwe[ai])
                            sub_mem[a_addr][8*ai +: 8] <= a_wdata[8*ai +: 8];
                    end
                    r_qa <= sub_mem[a_addr];
                end
            end

            always @(posedge clk) begin
                if (b_en) begin
                    for (bi = 0; bi < BWE_W; bi = bi + 1) begin
                        if (b_bwe[bi])
                            sub_mem[b_addr][8*bi +: 8] <= b_wdata[8*bi +: 8];
                    end
                    r_qb <= sub_mem[b_addr];
                end
            end
            assign a_rdata = r_qa;
        end else begin : g_word_we_b
            // Two-process True Dual-Port READ_FIRST template with word write enable.
            if (WORD_WE_A != 0) begin : g_wwe_a4
                integer awi;
                always @(posedge clk) begin
                    if (a_en) begin
                        for (awi = 0; awi < AWE_W; awi = awi + 1) begin
                            if (a_we[awi])
                                sub_mem[a_addr][32*awi +: 32] <= a_wdata[32*awi +: 32];
                        end
                        r_qa <= sub_mem[a_addr];
                    end
                end
            end else begin : g_wwe_a1
                always @(posedge clk) begin
                    if (a_en) begin
                        if (a_we[0])
                            sub_mem[a_addr] <= a_wdata;
                        r_qa <= sub_mem[a_addr];
                    end
                end
            end

            always @(posedge clk) begin
                if (b_en) begin
                    if (b_bwe[0])
                        sub_mem[b_addr] <= b_wdata;
                    r_qb <= sub_mem[b_addr];
                end
            end
            assign a_rdata = r_qa;
        end
    endgenerate

    assign b_rdata = r_qb;

endmodule
