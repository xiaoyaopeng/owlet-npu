// Open-NPU RTL — Generic Dual-Port Synchronous SRAM (4x128-bit Physical Architecture)
// SPDX-License-Identifier: Apache-2.0
//
// True dual-port SRAM: Port A (read/write), Port B (read/write).
// When synthesized (`ifdef SYNTHESIS) with PORT_B_W == 16*DATA_W and DEPTH%16 == 0
// (e.g. 12 KB parameter SRAM: 3072 x 32-bit = 4 x (192 x 128-bit) sub-banks),
// maps directly into 4 independent 128-bit dual-port SRAM macros with 4-way
// sub-bank address carry and word write-enable on Port A (4x fewer ASIC macros
// than 16x32-bit).

`include "npu_defines.vh"

module npu_sram #(
    parameter DATA_W         = 32,
    parameter DEPTH          = 1024,
    parameter ADDR_W         = $clog2(DEPTH),
    parameter PORT_A_W       = DATA_W,
    parameter PORT_B_W       = DATA_W,
    parameter EXTERNAL_ROT_A = 0,
    parameter PORT_A_WR_ONLY = 0,
    parameter PORT_B_RD_ONLY = 0,
    parameter B_WORD0_ONLY_SUBROT = 0 // 1: 512b reads are 4-word (16B) aligned; only word 0 [31:0] needs b_addr[1:0] mux
)(
    input  wire                         clk,

    // ─── Port A (DMA write / read) ───
    input  wire                         a_en,
    input  wire [(PORT_A_W/DATA_W)-1:0] a_we,
    input  wire [ADDR_W-1:0]            a_addr,
    input  wire [PORT_A_W-1:0]          a_wdata,
    output reg  [DATA_W-1:0]            a_rdata,

    // ─── Port B (read/write) ───
    input  wire                         b_en,
    input  wire                         b_we,
    input  wire [ADDR_W-1:0]            b_addr,
    input  wire [DATA_W-1:0]            b_wdata,
    output reg  [PORT_B_W-1:0]          b_rdata
);

    localparam PORT_A_WORDS = PORT_A_W / DATA_W;
    localparam PORT_B_WORDS = PORT_B_W / DATA_W;

`ifdef SYNTHESIS
    generate
        if ((DATA_W == 32) && (PORT_B_WORDS == 16) && ((DEPTH % 16) == 0) && (DEPTH >= 32)) begin : gen_phys_4x128
            localparam SUB_DEPTH  = DEPTH / 16;
            localparam SUB_ADDR_W = $clog2(SUB_DEPTH);
            localparam [SUB_ADDR_W:0] SUB_DEPTH_U = SUB_DEPTH[SUB_ADDR_W:0];
            localparam IS_POW2    = (SUB_DEPTH == (1 << SUB_ADDR_W));
            localparam PB_BWE     = (PORT_B_RD_ONLY != 0) ? 0 : 1;
            localparam PB_BWE_W   = (PB_BWE != 0) ? 16 : 1;

            wire [3:0]            a_rot = a_addr[3:0];
            wire [1:0]            a_sb  = a_addr[3:2];
            wire [SUB_ADDR_W-1:0] a_row = a_addr[ADDR_W-1:4];
            wire [3:0]            b_rot = b_addr[3:0];
            wire [1:0]            b_sb  = b_addr[3:2];
            wire [1:0]            b_w   = b_addr[1:0];
            wire [SUB_ADDR_W-1:0] b_row = b_addr[ADDR_W-1:4];

            wire [127:0] sb_a_rdata [0:3];
            wire [127:0] sb_b_rdata [0:3];
            wire [3:0]   sb_b_oob_w;

            reg  [3:0]  r_a_rot;
            reg  [3:0]  r_b_rot;
            reg  [3:0]  r_b_oob;

            always @(posedge clk) begin
                if (a_en)
                    r_a_rot <= a_rot;
                if (b_en) begin
                    r_b_rot <= b_rot;
                    r_b_oob <= sb_b_oob_w;
                end
            end

            // Hoist Port-A word rotation ONCE outside the 4 sub-banks, or bypass
            // completely when upstream DMA pre-rotates a_wdata at its output FF.
            wire [PORT_A_W-1:0] a_wd_rot;
            if ((EXTERNAL_ROT_A != 0) || (PORT_A_WORDS == 1)) begin : g_pa_rot1
                assign a_wd_rot = a_wdata;
            end else if (PORT_A_WORDS == 4) begin : g_pa_rot4
                wire [PORT_A_W-1:0] a_rs0 = a_rot[0]
                    ? {a_wdata[3*DATA_W-1:0], a_wdata[4*DATA_W-1:3*DATA_W]} : a_wdata;
                assign a_wd_rot = a_rot[1]
                    ? {a_rs0[2*DATA_W-1:0], a_rs0[4*DATA_W-1:2*DATA_W]} : a_rs0;
            end else begin : g_pa_rot2
                assign a_wd_rot = a_rot[0]
                    ? {a_wdata[DATA_W-1:0], a_wdata[2*DATA_W-1:DATA_W]} : a_wdata;
            end

            genvar sb, wl;
            for (sb = 0; sb < 4; sb = sb + 1) begin : g_sb
                wire a_carry;
                if (sb == 3) begin : g_ac3
                    assign a_carry = 1'b0;
                end else begin : g_acn
                    assign a_carry = (sb[1:0] < a_sb);
                end
                wire [SUB_ADDR_W:0]   a_row_ext = {1'b0, a_row} + {{SUB_ADDR_W{1'b0}}, a_carry};
                wire                  sb_a_oob;
                if (IS_POW2) begin : g_aoob_p2
                    assign sb_a_oob = a_row_ext[SUB_ADDR_W];
                end else begin : g_aoob_np2
                    assign sb_a_oob = (a_row_ext >= SUB_DEPTH_U);
                end
                wire [SUB_ADDR_W-1:0] sb_a_addr = a_row_ext[SUB_ADDR_W-1:0];
                wire [3:0]            sb_a_we;
                wire [127:0]          sb_a_wd;

                for (wl = 0; wl < 4; wl = wl + 1) begin : g_aw
                    wire [3:0] slot = {sb[1:0], wl[1:0]};
                    wire [3:0] a_k  = slot - a_rot;
                    if (PORT_A_WORDS == 1) begin : g_pa1
                        assign sb_a_we[wl]           = (a_k == 4'd0) && a_we[0] && !sb_a_oob;
                        assign sb_a_wd[32*wl +: 32]  = a_wd_rot[31:0];
                    end else if (PORT_A_WORDS == 2) begin : g_pa2
                        assign sb_a_we[wl]           = (a_k < 4'd2) && a_we[a_k[0]] && !sb_a_oob;
                        assign sb_a_wd[32*wl +: 32]  = a_wd_rot[32*wl[0] +: 32];
                    end else begin : g_pa4
                        assign sb_a_we[wl]           = (a_k < 4'd4) && a_we[a_k[1:0]] && !sb_a_oob;
                        assign sb_a_wd[32*wl +: 32]  = a_wd_rot[32*wl[1:0] +: 32];
                    end
                end

                wire b_carry;
                if (sb == 3) begin : g_bc3
                    assign b_carry = 1'b0;
                end else begin : g_bcn
                    assign b_carry = (sb[1:0] < b_sb);
                end
                wire [SUB_ADDR_W:0]   b_row_ext = {1'b0, b_row} + {{SUB_ADDR_W{1'b0}}, b_carry};
                wire                  sb_b_oob;
                if (IS_POW2) begin : g_boob_p2
                    assign sb_b_oob = b_row_ext[SUB_ADDR_W];
                end else begin : g_boob_np2
                    assign sb_b_oob = (b_row_ext >= SUB_DEPTH_U);
                end
                wire [SUB_ADDR_W-1:0] sb_b_addr = b_row_ext[SUB_ADDR_W-1:0];
                wire [PB_BWE_W-1:0]   sb_b_bwe;
                if (PB_BWE != 0) begin : g_pb_bwe16
                    assign sb_b_bwe = (b_we && (sb[1:0] == b_sb) && !sb_b_oob)
                                    ? (16'h000F << {b_w, 2'b00})
                                    : 16'h0000;
                end else begin : g_pb_ro
                    assign sb_b_bwe = 1'b0;
                end

                assign sb_b_oob_w[sb] = sb_b_oob;

                npu_sram_dp_bank #(
                    .DATA_W         (128),
                    .DEPTH          (SUB_DEPTH),
                    .ADDR_W         (SUB_ADDR_W),
                    .BYTE_WE_B      (PB_BWE),
                    .WORD_WE_A      (1),
                    .PORT_A_WR_ONLY (PORT_A_WR_ONLY),
                    .PORT_B_RD_ONLY (PORT_B_RD_ONLY)
                ) u_sub_bank (
                    .clk     (clk),
                    .a_en    (a_en && !sb_a_oob),
                    .a_we    (sb_a_we),
                    .a_addr  (sb_a_addr),
                    .a_wdata (sb_a_wd),
                    .a_rdata (sb_a_rdata[sb]),
                    .b_en    (b_en && !sb_b_oob),
                    .b_bwe   (sb_b_bwe),
                    .b_addr  (sb_b_addr),
                    .b_wdata ({4{b_wdata}}),
                    .b_rdata (sb_b_rdata[sb])
                );
            end

            // 2-stage 4-way 128-bit sub-bank rotate + intra-128b word select.
            // When B_WORD0_ONLY_SUBROT=1 (u_sram_param), all 512-bit 4-ch loads are
            // 16B-aligned (b_addr[1:0]==0) and scalar param reads only consume word 0,
            // replacing two 512-bit rotate stages (~1K LUTs) with a 32-bit 4:1 mux.
            wire [511:0] b_rd_s1;
            wire [511:0] b_rd_s3;
            genvar qi;
            for (qi = 0; qi < 4; qi = qi + 1) begin : g_b_rot128
                wire [1:0] src_q = r_b_rot[3:2] + qi[1:0];
                assign b_rd_s1[128*qi +: 128] = r_b_oob[src_q] ? 128'd0 : sb_b_rdata[src_q];
            end
            if (B_WORD0_ONLY_SUBROT != 0) begin : g_b_subrot_w0
                wire [31:0] b_rd_w0 = (r_b_rot[1:0] == 2'd0) ? b_rd_s1[ 31:  0]
                                    : (r_b_rot[1:0] == 2'd1) ? b_rd_s1[ 63: 32]
                                    : (r_b_rot[1:0] == 2'd2) ? b_rd_s1[ 95: 64]
                                                             : b_rd_s1[127: 96];
                assign b_rd_s3 = {b_rd_s1[511:32], b_rd_w0};
            end else begin : g_b_subrot_full
                wire [511:0] b_rd_s2 = r_b_rot[0] ? {b_rd_s1[31:0], b_rd_s1[511:32]} : b_rd_s1;
                assign b_rd_s3       = r_b_rot[1] ? {b_rd_s2[63:0], b_rd_s2[511:64]} : b_rd_s2;
            end

            always @(*) begin
                a_rdata = (PORT_A_WR_ONLY != 0) ? 32'd0
                        : sb_a_rdata[r_a_rot[3:2]][32*r_a_rot[1:0] +: 32];
                b_rdata = b_rd_s3;
            end
        end else begin : gen_synth_generic
            reg [DATA_W-1:0] mem [0:DEPTH-1];
            integer aw, bw;
            always @(posedge clk) begin
                if (a_en) begin
                    for (aw = 0; aw < PORT_A_WORDS; aw = aw + 1)
                        if (a_we[aw] && ({1'b0, a_addr} + aw[ADDR_W:0] < DEPTH[ADDR_W:0]))
                            mem[a_addr + aw[ADDR_W-1:0]] <= a_wdata[DATA_W*aw +: DATA_W];
                    a_rdata <= mem[a_addr];
                end
                if (b_en) begin
                    if (b_we)
                        mem[b_addr] <= b_wdata;
                    for (bw = 0; bw < PORT_B_WORDS; bw = bw + 1)
                        if ({1'b0, b_addr} + bw[ADDR_W:0] < DEPTH[ADDR_W:0])
                            b_rdata[DATA_W*bw +: DATA_W] <= mem[b_addr + bw[ADDR_W-1:0]];
                        else
                            b_rdata[DATA_W*bw +: DATA_W] <= {DATA_W{1'b0}};
                end
            end
        end
    endgenerate
`else
    // ─── Behavioral linear memory array (for cocotb `.mem[addr]` tests) ───
    reg [DATA_W-1:0] mem [0:DEPTH-1];

    generate
        if (PORT_A_WORDS == 1) begin : gen_porta_narrow
            always @(posedge clk) begin
                if (a_en) begin
                    if (a_we[0])
                        mem[a_addr] <= a_wdata;
                    a_rdata <= mem[a_addr];
                end
            end
        end else begin : gen_porta_wide
            integer aw;
            always @(posedge clk) begin
                if (a_en) begin
                    for (aw = 0; aw < PORT_A_WORDS; aw = aw + 1)
                        if (a_we[aw])
                            mem[a_addr + aw] <= a_wdata[DATA_W*aw +: DATA_W];
                end
            end
            always @(posedge clk) begin
                if (a_en)
                    a_rdata <= mem[a_addr];
            end
        end
    endgenerate

    generate
        if (PORT_B_WORDS == 1) begin : gen_portb_narrow
            always @(posedge clk) begin
                if (b_en) begin
                    if (b_we)
                        mem[b_addr] <= b_wdata;
                    b_rdata <= mem[b_addr];
                end
            end
        end else begin : gen_portb_wide
            integer bw;
            always @(posedge clk) begin
                if (b_en && b_we)
                    mem[b_addr] <= b_wdata;
            end
            always @(posedge clk) begin
                if (b_en) begin
                    for (bw = 0; bw < PORT_B_WORDS; bw = bw + 1)
                        if ({1'b0, b_addr} + bw[ADDR_W:0] < DEPTH[ADDR_W:0])
                            b_rdata[DATA_W*bw +: DATA_W] <= mem[b_addr + bw[ADDR_W-1:0]];
                        else
                            b_rdata[DATA_W*bw +: DATA_W] <= {DATA_W{1'b0}};
                end
            end
        end
    endgenerate
`endif

endmodule
